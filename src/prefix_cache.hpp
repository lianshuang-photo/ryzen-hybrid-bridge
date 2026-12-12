#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ryzen_bridge_cache {

inline bool validate_raw_chatml(const std::string& body) {
    const std::string start_tag = "<|im_start|>";
    const std::string end_tag = "<|im_end|>";
    if (body.rfind(start_tag, 0) != 0) return false;
    size_t pos = 0;
    for (;;) {
        const size_t role_begin = pos + start_tag.size();
        const size_t next_start = body.find(start_tag, role_begin);
        if (next_start == std::string::npos) {
            const std::string assistant_header = "assistant";
            if (body.compare(role_begin, assistant_header.size(), assistant_header) != 0) return false;
            const size_t after_role = role_begin + assistant_header.size();
            const bool valid_nl =
                (after_role < body.size() && body[after_role] == '\n') ||
                (after_role + 1 < body.size() && body[after_role] == '\r' && body[after_role + 1] == '\n');
            if (!valid_nl) return false;
            return body.find(end_tag, role_begin) == std::string::npos;
        }
        const size_t end_pos = body.find(end_tag, role_begin);
        if (end_pos == std::string::npos || end_pos > next_start) return false;
        pos = next_start;
    }
}

inline size_t plan_aligned_anchor(size_t total_tokens, size_t cached_tokens, size_t min_gain = 64) {
    const size_t aligned = total_tokens > 512 ? ((total_tokens - 1) / 512) * 512 : 0;
    return (aligned > cached_tokens && aligned >= cached_tokens + min_gain) ? aligned : 0;
}

struct PrefixMatch {
    int source_seq = -1;
    size_t matched_tokens = 0;
};

struct AllocSegment {
    uint64_t alloc_id = 0;
    size_t count = 0;
};

template <class MemoryOps, class Token = int32_t>
class PrefixCache {
public:
    static constexpr size_t kMinSlotGain = 64;

    explicit PrefixCache(size_t slot_count, size_t capacity = 32768)
        : capacity_(capacity) {
        slots_.reserve(slot_count);
        for (size_t i = 0; i < slot_count; ++i) {
            slots_.push_back(Slot{static_cast<int>(i + 1), {}, {}, 0});
        }
    }

    size_t slot_count() const { return slots_.size(); }

    void clear(MemoryOps& ops) {
        ops.clear();
        live_tokens_.clear();
        live_segments_.clear();
        for (auto& slot : slots_) {
            slot.tokens.clear();
            slot.segments.clear();
            slot.stamp = 0;
        }
    }

    bool verify_seq(MemoryOps& ops, int seq_id, size_t expected_len) const {
        if (seq_id == 0) {
            return expected_len > 0 && ops.verify_seq(0, expected_len);
        }
        for (const auto& slot : slots_) {
            if (slot.seq_id == seq_id) {
                return expected_len > 0 && slot.tokens.size() == expected_len && ops.verify_seq(seq_id, expected_len);
            }
        }
        return false;
    }

    PrefixMatch find_best(MemoryOps& ops, const std::vector<Token>& target) const {
        PrefixMatch best;
        auto consider = [&](int seq_id, const std::vector<Token>& cand) {
            if (cand.empty() || cand.size() >= target.size() || cand.size() <= best.matched_tokens) return;
            if (!ops.verify_seq(seq_id, cand.size())) return;
            if (std::equal(cand.begin(), cand.end(), target.begin())) {
                best.source_seq = seq_id;
                best.matched_tokens = cand.size();
            }
        };
        consider(0, live_tokens_);
        for (const auto& slot : slots_) {
            consider(slot.seq_id, slot.tokens);
        }
        return best;
    }

    size_t distinct_existing_cells(bool include_live) const {
        std::vector<AllocSegment> seen;
        if (include_live) {
            seen.insert(seen.end(), live_segments_.begin(), live_segments_.end());
        }
        for (const auto& slot : slots_) {
            if (!slot.tokens.empty()) {
                seen.insert(seen.end(), slot.segments.begin(), slot.segments.end());
            }
        }
        if (seen.empty()) return 0;
        std::sort(seen.begin(), seen.end(), [](const AllocSegment& a, const AllocSegment& b) {
            return a.alloc_id < b.alloc_id;
        });
        size_t total = seen[0].count;
        for (size_t i = 1; i < seen.size(); ++i) {
            if (seen[i].alloc_id != seen[i - 1].alloc_id) {
                total += seen[i].count;
            }
        }
        return total;
    }

    size_t ensure_capacity(MemoryOps& ops, size_t new_unshared_cells, int protected_seq) {
        size_t evicted = 0;
        const bool include_live = !live_segments_.empty();
        for (;;) {
            const size_t existing = distinct_existing_cells(include_live);
            if (existing + new_unshared_cells <= capacity_) break;
            Slot* victim = nullptr;
            for (auto& slot : slots_) {
                if (slot.tokens.empty() || slot.seq_id == protected_seq) continue;
                if (!victim || slot.stamp < victim->stamp) victim = &slot;
            }
            if (!victim) break;
            ops.seq_rm(victim->seq_id);
            victim->tokens.clear();
            victim->segments.clear();
            victim->stamp = 0;
            ++evicted;
        }
        return evicted;
    }

    void reset_seq0_fresh(const Token* imported_tokens = nullptr, size_t imported_len = 0) {
        live_tokens_.clear();
        live_segments_.clear();
        if (imported_tokens && imported_len > 0) {
            live_tokens_.assign(imported_tokens, imported_tokens + imported_len);
            live_segments_.push_back(AllocSegment{++next_alloc_id_, imported_len});
        }
    }

    void record_seq0_eval(const Token* tokens, size_t count) {
        if (!tokens || count == 0) return;
        live_tokens_.insert(live_tokens_.end(), tokens, tokens + count);
        live_segments_.push_back(AllocSegment{++next_alloc_id_, count});
    }

    bool restore_to_seq0(MemoryOps& ops, int source_seq, size_t matched_tokens) {
        if (source_seq == 0) {
            return live_tokens_.size() == matched_tokens && ops.verify_seq(0, matched_tokens);
        }
        for (auto& slot : slots_) {
            if (slot.seq_id == source_seq && !slot.tokens.empty() && slot.tokens.size() == matched_tokens) {
                slot.stamp = ++clock_;
                ops.seq_rm(0);
                ops.seq_cp(source_seq, 0);
                if (!ops.verify_seq(0, matched_tokens)) {
                    reset_seq0_fresh();
                    return false;
                }
                live_tokens_ = slot.tokens;
                live_segments_ = slot.segments;
                return true;
            }
        }
        return false;
    }

    void touch(int seq_id) {
        for (auto& slot : slots_) {
            if (slot.seq_id == seq_id && !slot.tokens.empty()) {
                slot.stamp = ++clock_;
                return;
            }
        }
    }

    void save_from_seq0(MemoryOps& ops) {
        if (slots_.empty() || live_tokens_.empty() || !ops.verify_seq(0, live_tokens_.size())) return;
        for (auto& slot : slots_) {
            if (slot.tokens == live_tokens_) {
                slot.stamp = ++clock_;
                return;
            }
        }
        Slot* victim = nullptr;
        for (auto& slot : slots_) {
            if (slot.tokens.empty()) {
                victim = &slot;
                break;
            }
            if (!victim || slot.stamp < victim->stamp) victim = &slot;
        }
        if (!victim) return;
        ops.seq_rm(victim->seq_id);
        ops.seq_cp(0, victim->seq_id);
        victim->tokens = live_tokens_;
        victim->segments = live_segments_;
        victim->stamp = ++clock_;
    }

    const std::vector<Token>& live_tokens() const { return live_tokens_; }

    const std::vector<Token>& slot_tokens(size_t index) const {
        static const std::vector<Token> empty;
        return index < slots_.size() ? slots_[index].tokens : empty;
    }

private:
    struct Slot {
        int seq_id = 0;
        std::vector<Token> tokens;
        std::vector<AllocSegment> segments;
        uint64_t stamp = 0;
    };

    size_t capacity_ = 32768;
    std::vector<Slot> slots_;
    std::vector<Token> live_tokens_;
    std::vector<AllocSegment> live_segments_;
    uint64_t clock_ = 0;
    uint64_t next_alloc_id_ = 0;
};

} // namespace ryzen_bridge_cache

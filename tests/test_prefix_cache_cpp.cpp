#define RYZEN_BRIDGE_EMBEDDED
#include "../src/flm_worker.cpp"
#undef RYZEN_BRIDGE_EMBEDDED
#include "../src/prefix_cache.hpp"
#include "../src/generation_limits.hpp"
#include <sstream>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

using ryzen_bridge_cache::PrefixCache;
using ryzen_bridge_cache::PrefixMatch;
using ryzen_bridge_cache::plan_aligned_anchor;
using ryzen_bridge_cache::validate_raw_chatml;

struct FakeMemoryOps {
    std::map<int, std::vector<int32_t>> seqs;
    std::vector<int> removed_history;
    int rm_count = 0;
    int cp_count = 0;

    void clear() { seqs.clear(); }

    bool verify_seq(int seq_id, size_t expected_len) const {
        auto it = seqs.find(seq_id);
        return expected_len > 0 && it != seqs.end() && it->second.size() == expected_len;
    }

    void seq_rm(int seq_id) {
        if (seqs.erase(seq_id) > 0 && seq_id >= 1) {
            removed_history.push_back(seq_id);
        }
        ++rm_count;
    }

    void seq_cp(int src, int dst) {
        auto it = seqs.find(src);
        CHECK(it != seqs.end());
        seqs[dst] = it->second;
        ++cp_count;
    }

    void load_fresh(const std::vector<int32_t>& tokens) {
        seqs[0] = tokens;
    }

    void append_seq0(const std::vector<int32_t>& delta) {
        auto& s = seqs[0];
        s.insert(s.end(), delta.begin(), delta.end());
    }
};

static std::vector<int32_t> make_tokens(size_t count, int32_t seed = 100) {
    std::vector<int32_t> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = seed + static_cast<int32_t>(i);
    return out;
}

static void test_shared_lineage_accounting_and_no_spurious_eviction() {
    FakeMemoryOps ops;
    PrefixCache<FakeMemoryOps, int32_t> cache(3, 32768);

    // Turn 1: NPU imports 7168, saves trunk slot 1, evaluates 215 tail, saves end slot 2.
    auto doc1 = make_tokens(7383, 1);
    ops.seq_rm(0);
    cache.reset_seq0_fresh();
    CHECK(cache.ensure_capacity(ops, doc1.size() + 96, -1) == 0);
    ops.load_fresh(std::vector<int32_t>(doc1.begin(), doc1.begin() + 7168));
    cache.reset_seq0_fresh(doc1.data(), 7168);
    cache.save_from_seq0(ops);
    ops.append_seq0(std::vector<int32_t>(doc1.begin() + 7168, doc1.end()));
    cache.record_seq0_eval(doc1.data() + 7168, 215);
    cache.save_from_seq0(ops);
    CHECK(cache.distinct_existing_cells(true) == 7383);

    // Turn 2: Different 209-token tail sharing the 7168 trunk -> fills slot 3.
    auto doc2 = std::vector<int32_t>(doc1.begin(), doc1.begin() + 7168);
    auto q2 = make_tokens(209, 50000);
    doc2.insert(doc2.end(), q2.begin(), q2.end());
    PrefixMatch hit2 = cache.find_best(ops, doc2);
    CHECK(hit2.source_seq == 1 && hit2.matched_tokens == 7168);
    ops.seq_rm(0);
    cache.reset_seq0_fresh();
    CHECK(cache.ensure_capacity(ops, (doc2.size() - hit2.matched_tokens) + 96, hit2.source_seq) == 0);
    CHECK(cache.restore_to_seq0(ops, hit2.source_seq, hit2.matched_tokens));
    ops.append_seq0(q2);
    cache.record_seq0_eval(q2.data(), q2.size());
    cache.save_from_seq0(ops);
    // Shared 7168 trunk counted once + 215 + 209 = 7592 (not 7168 + 7383 + 7377 = 21928!).
    CHECK(cache.distinct_existing_cells(true) == 7592);

    // Turn 3: Extend from 7168 trunk by 24,000 more tokens (7592 + 24000 = 31592 <= 32768) -> 0 evictions!
    auto doc3 = std::vector<int32_t>(doc1.begin(), doc1.begin() + 7168);
    auto q3 = make_tokens(24000, 90000);
    doc3.insert(doc3.end(), q3.begin(), q3.end());
    PrefixMatch hit3 = cache.find_best(ops, doc3);
    CHECK(hit3.source_seq == 1 && hit3.matched_tokens == 7168);
    ops.seq_rm(0);
    cache.reset_seq0_fresh();
    CHECK(cache.ensure_capacity(ops, (doc3.size() - hit3.matched_tokens) + 96, hit3.source_seq) == 0);
    CHECK(!cache.slot_tokens(0).empty());
    CHECK(!cache.slot_tokens(1).empty());
    CHECK(!cache.slot_tokens(2).empty());
}

static void test_mru_touch_preserves_shared_trunk_across_five_questions() {
    FakeMemoryOps ops;
    PrefixCache<FakeMemoryOps, int32_t> cache(3, 32768);

    auto base = make_tokens(7168, 10);
    auto q1 = base;
    auto tail1 = make_tokens(215, 10000);
    q1.insert(q1.end(), tail1.begin(), tail1.end());

    ops.load_fresh(base);
    cache.reset_seq0_fresh(base.data(), base.size());
    cache.save_from_seq0(ops); // slot 1 holds 7168 trunk
    ops.append_seq0(tail1);
    cache.record_seq0_eval(tail1.data(), tail1.size());
    cache.save_from_seq0(ops); // slot 2 holds q1

    for (int turn = 2; turn <= 5; ++turn) {
        auto q = base;
        auto tail = make_tokens(200, 20000 + turn * 1000);
        q.insert(q.end(), tail.begin(), tail.end());
        PrefixMatch hit = cache.find_best(ops, q);
        CHECK(hit.source_seq == 1 && hit.matched_tokens == 7168);
        ops.seq_rm(0);
        cache.reset_seq0_fresh();
        CHECK(cache.restore_to_seq0(ops, hit.source_seq, hit.matched_tokens));
        ops.append_seq0(tail);
        cache.record_seq0_eval(tail.data(), tail.size());
        cache.save_from_seq0(ops);
        CHECK(cache.slot_tokens(0).size() == 7168);
    }
}

static void test_disjoint_lineage_lru_eviction() {
    FakeMemoryOps ops;
    PrefixCache<FakeMemoryOps, int32_t> cache(3, 32768);

    // Import two disjoint 12,000-token sequences into slots 1 and 2 (total = 24,000).
    for (int i = 0; i < 2; ++i) {
        auto seq = make_tokens(12000, (i + 1) * 100000);
        ops.seq_rm(0);
        cache.reset_seq0_fresh();
        CHECK(cache.ensure_capacity(ops, seq.size(), -1) == 0);
        ops.load_fresh(seq);
        cache.reset_seq0_fresh(seq.data(), seq.size());
        cache.save_from_seq0(ops);
    }
    CHECK(cache.distinct_existing_cells(false) == 24000);

    // Touch slot 1 (oldest) so slot 2 becomes LRU.
    cache.touch(1);

    // Importing another disjoint 12,000-token sequence requires 24,000 + 12,000 = 36,000 > 32,768 -> evicts slot 2!
    auto seq3 = make_tokens(12000, 300000);
    ops.seq_rm(0);
    cache.reset_seq0_fresh();
    size_t evicted = cache.ensure_capacity(ops, seq3.size(), -1);
    CHECK(evicted == 1);
    CHECK(cache.slot_tokens(0).size() == 12000);
    CHECK(cache.slot_tokens(1).empty());
    CHECK(!ops.removed_history.empty() && ops.removed_history.back() == 2);
}

static void test_strict_prefix_and_helpers() {
    FakeMemoryOps ops;
    PrefixCache<FakeMemoryOps, int32_t> cache(3, 32768);

    auto base = make_tokens(512, 1);
    auto full = base;
    auto tail = make_tokens(100, 5000);
    full.insert(full.end(), tail.begin(), tail.end());

    ops.load_fresh(base);
    cache.reset_seq0_fresh(base.data(), base.size());
    cache.save_from_seq0(ops);
    ops.append_seq0(tail);
    cache.record_seq0_eval(tail.data(), tail.size());

    // Same length prompt as live seq 0 -> must match strictly shorter slot 1 (512), not 612.
    PrefixMatch hit = cache.find_best(ops, full);
    CHECK(hit.source_seq == 1 && hit.matched_tokens == 512);

    // Corrupted seq_pos_max invalidates slot 1.
    ops.seqs[1].pop_back();
    CHECK(!cache.verify_seq(ops, 1, 512));
    CHECK(cache.find_best(ops, full).source_seq == -1);

    // Aligned anchor planner checks.
    CHECK(plan_aligned_anchor(512, 0) == 0);
    CHECK(plan_aligned_anchor(576, 513) == 0);
    CHECK(plan_aligned_anchor(576, 500) == 0);
    CHECK(plan_aligned_anchor(576, 0) == 512);
    CHECK(plan_aligned_anchor(7383, 0) == 7168);
    CHECK(plan_aligned_anchor(7383, 7168) == 0);

    // Raw ChatML validator checks.
    CHECK(validate_raw_chatml("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"));
    CHECK(validate_raw_chatml("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\r\n<think>\n\n</think>\n\n"));
    CHECK(!validate_raw_chatml("<|im_start|>user\nhi<|im_end|>\n"));
    CHECK(!validate_raw_chatml("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhi<|im_end|>\n"));
    CHECK(!validate_raw_chatml("<|im_start|>user\nhi<|im_start|>assistant\n"));
    CHECK(!validate_raw_chatml("plain prompt"));
}

struct FakeNpuState {
    hybrid_engine_state snapshot;
    std::vector<int> tokens;
};

struct FakeNpuEngine : causal_lm {
    std::vector<int> live_tokens;
    int clear_calls = 0;
    int prefill_calls = 0;
    int read_calls = 0;
    int write_calls = 0;
    bool fail_next_write = false;
    bool emit_nan_next = false;

    void clear_context() override {
        ++clear_calls;
        live_tokens.clear();
    }

    void prefill(std::vector<int>& ids, void*) override {
        ++prefill_calls;
        live_tokens.insert(live_tokens.end(), ids.begin(), ids.end());
    }

    int get_current_context_length() override {
        return static_cast<int>(live_tokens.size());
    }
};

static hybrid_engine_state make_valid_snapshot(size_t n, bool inject_nan) {
    hybrid_engine_state s;
    s.filled = true;
    s.context_length = static_cast<int>(n);
    s.kv_from = 0;
    s.general_token_idx = static_cast<int>(n);
    s.state.resize(ryzen_bridge::kLayerCount);
    s.kv_k.resize(ryzen_bridge::kLayerCount);
    s.kv_v.resize(ryzen_bridge::kLayerCount);
    const size_t rec_words = ryzen_bridge::kKernel * ryzen_bridge::kChannels +
                             2 * ryzen_bridge::kValueHeads * ryzen_bridge::kHeadDim * ryzen_bridge::kHeadDim;
    for (size_t layer = 0; layer < ryzen_bridge::kLayerCount; ++layer) {
        if ((layer & 3u) == 3u) {
            s.kv_k[layer].resize(n * ryzen_bridge::kKvWidth);
            s.kv_v[layer].resize(n * ryzen_bridge::kKvWidth);
            if (inject_nan && layer == 3 && n > 0) s.kv_k[layer].data()[0] = 0x7FC0u;
        } else {
            s.state[layer].resize(rec_words);
        }
    }
    return s;
}

static FakeNpuEngine* g_eng_singleton = nullptr;

static flm_state* fake_state_new(void*) {
    return reinterpret_cast<flm_state*>(new FakeNpuState());
}
static void fake_state_free(flm_state* st) {
    delete reinterpret_cast<FakeNpuState*>(st);
}
static int fake_state_read(void* engine, flm_state* st, int kv_from) {
    auto* eng = static_cast<FakeNpuEngine*>(engine);
    auto* fs = reinterpret_cast<FakeNpuState*>(st);
    CHECK(kv_from == 0);
    ++eng->read_calls;
    fs->tokens = eng->live_tokens;
    const bool inject_nan = eng->emit_nan_next;
    eng->emit_nan_next = false;
    fs->snapshot = make_valid_snapshot(fs->tokens.size(), inject_nan);
    return static_cast<int>(fs->tokens.size());
}
static int fake_state_write(void* engine, const flm_state* st) {
    auto* eng = static_cast<FakeNpuEngine*>(engine);
    const auto* fs = reinterpret_cast<const FakeNpuState*>(st);
    ++eng->write_calls;
    if (eng->fail_next_write) {
        eng->fail_next_write = false;
        return -1;
    }
    eng->live_tokens = fs->tokens;
    return static_cast<int>(eng->live_tokens.size());
}

static void write_tokens_file(const std::filesystem::path& req, const std::vector<int>& tokens) {
    std::filesystem::create_directories(req);
    auto part = req / "request.tokens.part";
    {
        std::ofstream out(part, std::ios::binary);
        out.write(reinterpret_cast<const char*>(tokens.data()),
                  static_cast<std::streamsize>(tokens.size() * sizeof(int)));
        CHECK(bool(out));
    }
    std::filesystem::rename(part, req / "request.tokens");
}

static std::string wait_file_text(const std::filesystem::path& path) {
    for (int i = 0; i < 2000; ++i) {
        if (std::filesystem::is_regular_file(path)) {
            std::ifstream in(path, std::ios::binary);
            return std::string((std::istreambuf_iterator<char>(in)), {});
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(false && "timed out waiting for worker output file");
    return {};
}

static void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void test_flm_worker_npu_prefix_cache_serve() {
    namespace fs = std::filesystem;
    const auto tmp = fs::temp_directory_path() / "ryzen_bridge_cpp_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    FakeNpuEngine eng;
    g_eng_singleton = &eng;
    flm_state_api api{};
    api.version = 1;
    api.struct_size = sizeof(api);
    api.state_new = fake_state_new;
    api.state_free = fake_state_free;
    api.state_read = fake_state_read;
    api.state_write = fake_state_write;
    api.state_context_length = [](const flm_state* st) -> int {
        return static_cast<int>(reinterpret_cast<const FakeNpuState*>(st)->tokens.size());
    };
    api.state_kv_from = [](const flm_state*) -> int { return 0; };
    api.state_estimate_bytes = [](const flm_state*, int, int) -> size_t { return 0; };

    set_env_var("FLM_BRIDGE_DIRECTORY", tmp.string().c_str());
    set_env_var("FLM_BRIDGE_FORMAT", "vulkan-f16");
    set_env_var("FLM_BRIDGE_PREFIX_CACHE", "1");

    std::thread srv([&]() { ryzen_bridge::attach(&eng, &api); });
    CHECK(wait_file_text(tmp / "attached") == "2");

    // Req 1: Cold 8 tokens -> clears context, prefills 8.
    auto t1 = make_tokens(8, 1);
    write_tokens_file(tmp / "request-1", t1);
    std::string m1 = wait_file_text(tmp / "request-1" / "meta.json");
    CHECK(fs::is_regular_file(tmp / "request-1" / "vulkan.bin"));
    CHECK(m1.find("\"npu_prefill_tokens\":8") != std::string::npos);
    CHECK(m1.find("\"npu_cached_tokens\":0") != std::string::npos);
    CHECK(eng.clear_calls == 1 && eng.prefill_calls == 1);

    // Req 2: Continue from Req 1 (8 -> 12 tokens) -> skips clear_context, appends 4 tokens!
    auto t2 = t1;
    t2.push_back(500); t2.push_back(501); t2.push_back(502); t2.push_back(503);
    write_tokens_file(tmp / "request-2", t2);
    std::string m2 = wait_file_text(tmp / "request-2" / "meta.json");
    CHECK(m2.find("\"npu_prefill_tokens\":12") != std::string::npos);
    CHECK(m2.find("\"npu_cached_tokens\":8") != std::string::npos);
    CHECK(eng.clear_calls == 1 && eng.prefill_calls == 2 && eng.write_calls == 0);
    CHECK(eng.live_tokens == t2);

    // Req 3: Unrelated 6 tokens -> clears context, saves into victim slot (LRU untouched slot 1 = t1).
    auto t3 = make_tokens(6, 900);
    write_tokens_file(tmp / "request-3", t3);
    std::string m3 = wait_file_text(tmp / "request-3" / "meta.json");
    CHECK(m3.find("\"npu_cached_tokens\":0") != std::string::npos);
    CHECK(eng.clear_calls == 2 && eng.prefill_calls == 3);

    // Req 4: Extend Req 2's 12 tokens -> slot holding 12 tokens is restored via state_write!
    auto t4 = t2;
    t4.push_back(600); t4.push_back(601);
    write_tokens_file(tmp / "request-4", t4);
    std::string m4 = wait_file_text(tmp / "request-4" / "meta.json");
    CHECK(m4.find("\"npu_prefill_tokens\":14") != std::string::npos);
    CHECK(m4.find("\"npu_cached_tokens\":12") != std::string::npos);
    CHECK(eng.write_calls == 1 && eng.clear_calls == 2 && eng.prefill_calls == 4);

    // Req 5: If state_write fails, falls back cleanly to clear_context + full prefill (t4 -> slot from t3 or t2).
    eng.fail_next_write = true;
    auto t5 = t2;
    t5.push_back(700);
    write_tokens_file(tmp / "request-5", t5);
    std::string m5 = wait_file_text(tmp / "request-5" / "meta.json");
    CHECK(m5.find("\"npu_prefill_tokens\":13") != std::string::npos);
    CHECK(m5.find("\"npu_cached_tokens\":0") != std::string::npos);
    CHECK(eng.write_calls == 2 && eng.clear_calls == 3);

    // Req 6: Exception during export invalidates live_tokens so Req 7 does not reuse corrupted live context.
    eng.emit_nan_next = true;
    auto t6 = make_tokens(7, 400);
    write_tokens_file(tmp / "request-6", t6);
    std::string err6 = wait_file_text(tmp / "request-6" / "error");
    CHECK(err6.find("NaN") != std::string::npos);

    auto t7 = t6;
    t7.push_back(499);
    write_tokens_file(tmp / "request-7", t7);
    std::string m7 = wait_file_text(tmp / "request-7" / "meta.json");
    CHECK(m7.find("\"npu_cached_tokens\":0") != std::string::npos);

    // Req 8: Legacy flm2 transfer also publishes meta.json with npu_cached_tokens before state.bin.
    set_env_var("FLM_BRIDGE_FORMAT", "flm2");
    auto t8 = t7;
    t8.push_back(800);
    write_tokens_file(tmp / "request-8", t8);
    CHECK(!wait_file_text(tmp / "request-8" / "state.bin").empty());
    std::string m8 = wait_file_text(tmp / "request-8" / "meta.json");
    CHECK(m8.find("\"npu_prefill_tokens\":9") != std::string::npos);
    CHECK(m8.find("\"npu_cached_tokens\":8") != std::string::npos);

    {
        std::ofstream q(tmp / "quit");
    }
    wait_file_text(tmp / "stopped");
    srv.join();
    fs::remove_all(tmp, ec);
}

} // namespace

static void test_generation_limits() {
    ryzen_bridge::GenerationLimits limits;
    std::istringstream input("0 1 1 2 454e44 e4b8ad0a");
    limits.read(input);
    for (int i = 0; i < 95; ++i) CHECK(!limits.repeated(i % 3));
    CHECK(!limits.advance(2, 96, false, false));
    limits.thinking = 1024;
    CHECK(limits.advance(0, 97, false, false));
    CHECK(limits.thinking == 97);
    CHECK(limits.advance(42, 98, true, true));
    CHECK(!limits.thinking && limits.history.empty());
    CHECK(limits.push("abcE") == "abc");
    CHECK(limits.push("XEN") == "EX");
    CHECK(limits.push("Dignored").empty());
    CHECK(limits.stopped && limits.pending.empty());

    ryzen_bridge::GenerationLimits overlap;
    overlap.stops = {"ABCDE", "BC"};
    CHECK(overlap.push("AB").empty());
    CHECK(overlap.push("Cignored") == "A");
    CHECK(overlap.stopped);

    for (const auto& stops : {std::vector<std::string>{"User:", "\nUser:"},
                              std::vector<std::string>{"\nUser:", "User:"}}) {
        ryzen_bridge::GenerationLimits suffix_bulk;
        suffix_bulk.stops = stops;
        CHECK(suffix_bulk.push("hello\nUser: trailing") == "hello");
        CHECK(suffix_bulk.stopped && suffix_bulk.pending.empty());

        ryzen_bridge::GenerationLimits suffix_stream;
        suffix_stream.stops = stops;
        std::string streamed;
        for (const char c : std::string("hello\nUser: trailing")) {
            streamed += suffix_stream.push(std::string(1, c));
            if (suffix_stream.stopped) break;
        }
        CHECK(streamed == "hello");
        CHECK(suffix_stream.stopped && suffix_stream.pending.empty());
    }

    ryzen_bridge::GenerationLimits tools;
    tools.tools = true;
    const std::string call = "<tool_call>one</tool_call>";
    const auto parallel = call + "\n" + call;
    std::string visible;
    for (const char c : parallel) visible += tools.push(std::string(1, c));
    CHECK(visible == parallel && !tools.stopped);
    CHECK(tools.push("\n```") == "\n```");
    CHECK(tools.push(call + std::string(80, ' ')) == call + std::string(7, ' '));
    CHECK(tools.stopped);

    ryzen_bridge::GenerationLimits tools_and_stop;
    tools_and_stop.tools = true;
    tools_and_stop.stops = {"\n\nUser:"};
    CHECK(tools_and_stop.push(call + std::string(10, '\n')) == call + std::string(7, '\n'));
    CHECK(tools_and_stop.stopped && tools_and_stop.pending.empty());

    auto expect_read_error = [](const std::string& raw) {
        ryzen_bridge::GenerationLimits bad;
        std::istringstream ss(raw);
        bool threw = false;
        try {
            bad.read(ss);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    };
    expect_read_error("-1 0 0 0");
    expect_read_error("32769 0 0 0");
    expect_read_error("0 2 0 0");
    expect_read_error("0 0 0 -1");
    expect_read_error("0 0 0 33");
    expect_read_error("0 0 0 1");
    expect_read_error("0 0 0 1 4");
    expect_read_error("0 0 0 1 4A");
    expect_read_error("0 0 0 1 zz");
    expect_read_error("0 0 0 1 " + std::string(2050, 'a'));
    expect_read_error("0 0 0 0 41");
    expect_read_error("0 0 0 1 41 42");

    ryzen_bridge::GenerationLimits trailing_ws;
    std::istringstream ws_in("0 0 0 0   ");
    trailing_ws.read(ws_in);
    CHECK(trailing_ws.stops.empty());
}

int main() {
    test_generation_limits();
    test_shared_lineage_accounting_and_no_spurious_eviction();
    test_mru_touch_preserves_shared_trunk_across_five_questions();
    test_disjoint_lineage_lru_eviction();
    test_strict_prefix_and_helpers();
    test_flm_worker_npu_prefix_cache_serve();
    std::cout << "ALL_CPP_CACHE_TESTS_PASSED\n";
    return 0;
}

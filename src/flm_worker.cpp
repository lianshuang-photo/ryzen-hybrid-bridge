#include "utils/hybrid_state.hpp"
#ifndef RYZEN_BRIDGE_EMBEDDED
#include <dlfcn.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ryzen_bridge {

using Clock = std::chrono::steady_clock;

constexpr size_t kKernel = 3;
constexpr size_t kChannels = 8192;
constexpr size_t kHeadDim = 128;
constexpr size_t kValueHeads = 32;
constexpr size_t kKvWidth = 1024;
constexpr size_t kLayerCount = 32;
constexpr size_t kAttnLayers = 8;
constexpr size_t kRecLayers = 24;
constexpr int32_t kGgmlTypeF32 = 0;
constexpr int32_t kGgmlTypeF16 = 1;
constexpr int32_t kGgmlTypeBf16 = 30;
constexpr uint32_t kLlamaCheckpointMagic = 0xAF143CD8u;
constexpr uint32_t kFlmSnapshotMagic = 0x464c4d32u;

static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

template <class T>
static void write_value(std::ofstream& output, T value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

static void write_buffer(std::ofstream& output, const buffer<bf16>& data) {
    write_value(output, uint64_t(data.size()));
    if (data.size()) output.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(bf16));
}

template <class T>
static void put_le(uint8_t*& ptr, T value) {
    std::memcpy(ptr, &value, sizeof(value));
    ptr += sizeof(value);
}

static void put_tensor_header(uint8_t* dst, int32_t ggml_type, uint64_t bytes) {
    std::memcpy(dst, &ggml_type, sizeof(ggml_type));
    std::memcpy(dst + sizeof(ggml_type), &bytes, sizeof(bytes));
}

static void publish_text(const std::filesystem::path& path, const std::string& text) {
    auto temporary = path;
    temporary += ".part";
    std::ofstream output(temporary, std::ios::binary);
    output << text;
    output.close();
    if (!output) throw std::runtime_error("could not write bridge status");
    std::filesystem::rename(temporary, path);
}

static bool is_attn_layer(size_t layer) {
    return (layer & 3u) == 3u;
}

static const std::array<size_t, kValueHeads>& value_order() {
    static const std::array<size_t, kValueHeads> order = [] {
        std::array<size_t, kValueHeads> out{};
        for (size_t i = 0; i < 16; ++i) {
            out[i] = 2 * i;
            out[16 + i] = 2 * i + 1;
        }
        return out;
    }();
    return order;
}

static const std::array<size_t, kChannels>& channel_order() {
    static const std::array<size_t, kChannels> order = [] {
        std::array<size_t, kChannels> out{};
        const auto& vorder = value_order();
        for (size_t c = 0; c < 4096; ++c) out[c] = c;
        for (size_t h = 0; h < kValueHeads; ++h) {
            for (size_t d = 0; d < kHeadDim; ++d) {
                out[4096 + h * kHeadDim + d] = 4096 + vorder[h] * kHeadDim + d;
            }
        }
        return out;
    }();
    return order;
}

static inline float bf16_word_to_f32(uint16_t word) {
    uint32_t bits = static_cast<uint32_t>(word) << 16;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline uint16_t f32_to_f16_scalar(float v) {
    // IEEE-754 float32 -> binary16 round-to-nearest-even; inputs are clamped to [-65504, 65504].
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits < 0x38800000u) {
        // Subnormal or zero in fp16 (< 2^-14)
        if (abs_bits < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp = abs_bits >> 23;
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 113u - exp + 13u;
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky = (mant & (round_bit - 1u)) != 0u ? 1u : 0u;
        uint32_t sub = mant >> shift;
        if ((mant & round_bit) && (sticky || (sub & 1u))) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t exp = (abs_bits >> 23) - 112u;
    if (exp >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t mant = abs_bits & 0x007FFFFFu;
    uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
        if (half_mant == 0x400u) {
            half_mant = 0;
            if (exp + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | ((exp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | half_mant);
}

static bool convert_bf16_to_f16_scalar(const uint16_t* src, uint16_t* dst, size_t count) {
    bool ok = true;
    for (size_t i = 0; i < count; ++i) {
        const uint16_t w = src[i];
        if ((w & 0x7F80u) == 0x7F80u) {
            ok = false;
            continue;
        }
        float v = bf16_word_to_f32(w);
        if (v > 65504.0f) v = 65504.0f;
        else if (v < -65504.0f) v = -65504.0f;
        dst[i] = f32_to_f16_scalar(v);
    }
    return ok;
}

static bool check_bf16_finite_scalar(const uint16_t* src, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if ((src[i] & 0x7F80u) == 0x7F80u) return false;
    }
    return true;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512bw,avx512vl,f16c")))
static bool convert_bf16_to_f16_avx512(const uint16_t* src, uint16_t* dst, size_t count) {
    const __m256i mask_exp = _mm256_set1_epi16(0x7F80);
    const __m512 f16_max = _mm512_set1_ps(65504.0f);
    const __m512 f16_min = _mm512_set1_ps(-65504.0f);
    bool ok = true;
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __mmask16 bad = _mm256_cmpeq_epi16_mask(_mm256_and_si256(v, mask_exp), mask_exp);
        if (bad) ok = false;
        const __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16);
        const __m512 f32 = _mm512_castsi512_ps(u32);
        const __m512 clamped = _mm512_min_ps(_mm512_max_ps(f32, f16_min), f16_max);
        const __m256i f16 = _mm512_cvtps_ph(clamped, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f16);
    }
    if (i < count) {
        if (!convert_bf16_to_f16_scalar(src + i, dst + i, count - i)) ok = false;
    }
    return ok;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static bool check_bf16_finite_avx512(const uint16_t* src, size_t count) {
    const __m256i mask_exp = _mm256_set1_epi16(0x7F80);
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        if (_mm256_cmpeq_epi16_mask(_mm256_and_si256(v, mask_exp), mask_exp)) return false;
    }
    return check_bf16_finite_scalar(src + i, count - i);
}

static bool has_avx512_f16c() {
    static const bool supported = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("f16c");
    }();
    return supported;
}
#endif

static bool convert_bf16_to_f16(const uint16_t* src, uint16_t* dst, size_t count) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (has_avx512_f16c()) return convert_bf16_to_f16_avx512(src, dst, count);
#endif
    return convert_bf16_to_f16_scalar(src, dst, count);
}

static bool check_bf16_finite(const uint16_t* src, size_t count) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (has_avx512_f16c()) return check_bf16_finite_avx512(src, count);
#endif
    return check_bf16_finite_scalar(src, count);
}

static void cleanup_partial_file(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

#ifdef _WIN32
static std::string format_win32_error(const char* prefix, DWORD err) {
    if (err == ERROR_DISK_FULL || err == ERROR_HANDLE_DISK_FULL) {
        return std::string(prefix) + ": No space left on device (ENOSPC)";
    }
    return std::string(prefix) + " (win32 error " + std::to_string(err) + ")";
}
#else
static std::string format_posix_error(const char* prefix, int err) {
    if (err == ENOSPC) {
        return std::string(prefix) + ": No space left on device (ENOSPC)";
    }
    const char* msg = std::strerror(err);
    std::string out(prefix);
    if (msg && *msg) {
        out += ": ";
        out += msg;
    }
    out += " (errno " + std::to_string(err) + ")";
    return out;
}

static int allocate_file_space(int fd, size_t size) {
    if (size == 0 || size > static_cast<size_t>(std::numeric_limits<off_t>::max())) {
        return EOVERFLOW;
    }
    const off_t length = static_cast<off_t>(size);
#ifdef __linux__
    for (;;) {
        if (::fallocate(fd, 0, 0, length) == 0) return 0;
        const int err = errno;
        if (err == EINTR) continue;
        if (err != EOPNOTSUPP && err != ENOSYS) return err;
        break;
    }
#endif
#if !defined(__APPLE__)
    int err = 0;
    do {
        err = ::posix_fallocate(fd, 0, length);
    } while (err == EINTR);
    return err;
#else
    fstore_t store{F_ALLOCATECONTIG, F_PEOFPOSMODE, 0, length, 0};
    if (::fcntl(fd, F_PREALLOCATE, &store) != 0) {
        store.fst_flags = F_ALLOCATEALL;
        ::fcntl(fd, F_PREALLOCATE, &store);
    }
    return ::ftruncate(fd, length) == 0 ? 0 : errno;
#endif
}
#endif

class WritableMappedFile {
public:
    WritableMappedFile(const std::filesystem::path& path, size_t size) : size_(size) {
#ifdef _WIN32
        file_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                            CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error(format_win32_error("could not open direct checkpoint for writing",
                                                        GetLastError()));
        }
        LARGE_INTEGER li;
        li.QuadPart = static_cast<LONGLONG>(size_);
        if (!SetFilePointerEx(file_, li, nullptr, FILE_BEGIN) || !SetEndOfFile(file_)) {
            const DWORD err = GetLastError();
            close();
            cleanup_partial_file(path);
            throw std::runtime_error(format_win32_error("could not size direct checkpoint", err));
        }
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READWRITE,
                                      static_cast<DWORD>(size_ >> 32),
                                      static_cast<DWORD>(size_ & 0xFFFFFFFFu), nullptr);
        if (!mapping_) {
            const DWORD err = GetLastError();
            close();
            cleanup_partial_file(path);
            throw std::runtime_error(format_win32_error("could not map direct checkpoint", err));
        }
        data_ = static_cast<uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_WRITE, 0, 0, size_));
        if (!data_) {
            const DWORD err = GetLastError();
            close();
            cleanup_partial_file(path);
            throw std::runtime_error(format_win32_error("could not map view of direct checkpoint", err));
        }
#else
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd_ < 0) {
            throw std::runtime_error(format_posix_error("could not open direct checkpoint for writing", errno));
        }
        // Pre-allocate backing pages before mmap so a full tmpfs fails cleanly with ENOSPC instead of SIGBUS.
        const int alloc_err = allocate_file_space(fd_, size_);
        if (alloc_err != 0) {
            close();
            cleanup_partial_file(path);
            throw std::runtime_error(format_posix_error("could not allocate direct checkpoint", alloc_err));
        }
        void* mapped = ::mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (mapped == MAP_FAILED) {
            const int map_err = errno;
            close();
            cleanup_partial_file(path);
            throw std::runtime_error(format_posix_error("could not mmap direct checkpoint", map_err));
        }
        data_ = static_cast<uint8_t*>(mapped);
#endif
    }

    ~WritableMappedFile() {
        close();
    }

    WritableMappedFile(const WritableMappedFile&) = delete;
    WritableMappedFile& operator=(const WritableMappedFile&) = delete;

    uint8_t* data() const { return data_; }

    void close() {
#ifdef _WIN32
        if (data_) {
            UnmapViewOfFile(data_);
            data_ = nullptr;
        }
        if (mapping_) {
            CloseHandle(mapping_);
            mapping_ = nullptr;
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
        }
#else
        if (data_) {
            ::munmap(data_, size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

private:
    size_t size_ = 0;
    uint8_t* data_ = nullptr;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

static bool emit_vulkan_checkpoint(const hybrid_engine_state& context,
                                   const std::vector<int>& tokens,
                                   const std::filesystem::path& target_part,
                                   bool bf16_kv,
                                   size_t& out_bytes) {
    const size_t n = tokens.size();
    const size_t kv_elements = n * kKvWidth;
    const size_t conv_elements = kKernel * kChannels;
    const size_t gdn_elements = kValueHeads * kHeadDim * kHeadDim;
    const size_t expected_rec_words = conv_elements + 2 * gdn_elements;

    for (size_t layer = 0; layer < kLayerCount; ++layer) {
        if (is_attn_layer(layer)) {
            if (context.state[layer].size() != 0 ||
                context.kv_k[layer].size() != kv_elements ||
                context.kv_v[layer].size() != kv_elements) {
                throw std::runtime_error("unexpected Qwen3.5-4B attention state layout");
            }
        } else {
            if (context.state[layer].size() != expected_rec_words ||
                context.kv_k[layer].size() != 0 ||
                context.kv_v[layer].size() != 0) {
                throw std::runtime_error("unexpected Qwen3.5-4B recurrent state layout");
            }
        }
    }

    const size_t meta_bytes = 16 + n * 24;
    const size_t kv_section_header = 16;
    const size_t kv_block_bytes = 12 + kv_elements * sizeof(uint16_t);
    const size_t rec_section_header = 20;
    const size_t conv_block_bytes = 12 + conv_elements * sizeof(float);
    const size_t gdn_block_bytes = 12 + gdn_elements * sizeof(float);
    const size_t total_bytes = meta_bytes +
                               kv_section_header + 2 * kAttnLayers * kv_block_bytes +
                               rec_section_header + kRecLayers * (conv_block_bytes + gdn_block_bytes);
    out_bytes = total_bytes;

    WritableMappedFile mapped(target_part, total_bytes);
    uint8_t* base = mapped.data();
    uint8_t* cursor = base;

    put_le(cursor, uint32_t(kLlamaCheckpointMagic));
    put_le(cursor, uint32_t(0));
    put_le(cursor, uint32_t(1));
    put_le(cursor, uint32_t(n));

    for (size_t i = 0; i < n; ++i) {
        const int32_t pos = static_cast<int32_t>(i);
        put_le(cursor, pos);
        put_le(cursor, int32_t(1));
        put_le(cursor, pos);
        put_le(cursor, pos);
        put_le(cursor, static_cast<int32_t>(tokens[i]));
        put_le(cursor, int32_t(0));
    }

    put_le(cursor, uint32_t(0));
    put_le(cursor, uint32_t(kAttnLayers));
    put_le(cursor, uint32_t(0));
    put_le(cursor, uint32_t(0));

    struct Task {
        enum Kind { kKv, kRecurrent } kind;
        size_t layer;
        bool is_v;
        uint8_t* dst;
    };
    std::vector<Task> tasks;
    tasks.reserve(2 * kAttnLayers + kRecLayers);

    const int32_t kv_type = bf16_kv ? kGgmlTypeBf16 : kGgmlTypeF16;
    const uint64_t kv_row_bytes = kKvWidth * sizeof(uint16_t);
    for (int is_v = 0; is_v < 2; ++is_v) {
        for (size_t layer = 3; layer < kLayerCount; layer += 4) {
            put_tensor_header(cursor, kv_type, kv_row_bytes);
            tasks.push_back(Task{Task::kKv, layer, is_v != 0, cursor + 12});
            cursor += kv_block_bytes;
        }
    }

    put_le(cursor, uint32_t(1));
    put_le(cursor, static_cast<uint32_t>(n - 1));
    put_le(cursor, uint32_t(0));
    put_le(cursor, uint32_t(0));
    put_le(cursor, uint32_t(kLayerCount));

    uint8_t* conv_base = cursor;
    for (size_t i = 0; i < kRecLayers; ++i) {
        put_tensor_header(cursor, kGgmlTypeF32, conv_elements * sizeof(float));
        cursor += conv_block_bytes;
    }
    uint8_t* gdn_base = cursor;
    for (size_t i = 0; i < kRecLayers; ++i) {
        put_tensor_header(cursor, kGgmlTypeF32, gdn_elements * sizeof(float));
        cursor += gdn_block_bytes;
    }
    if (static_cast<size_t>(cursor - base) != total_bytes) {
        throw std::runtime_error("internal checkpoint size mismatch");
    }

    size_t rec_idx = 0;
    for (size_t layer = 0; layer < kLayerCount; ++layer) {
        if (is_attn_layer(layer)) continue;
        // Pack conv + GDN pointers into a single task per layer using rec_idx.
        tasks.push_back(Task{Task::kRecurrent, layer, false,
                             reinterpret_cast<uint8_t*>(rec_idx)});
        ++rec_idx;
    }

    const auto& c_order = channel_order();
    const auto& v_order = value_order();
    std::atomic<size_t> next_task{0};
    std::atomic<bool> finite_ok{true};

    const unsigned hw = std::thread::hardware_concurrency();
    const size_t n_threads = std::min<size_t>(tasks.size(), std::max<size_t>(1, std::min<unsigned>(hw ? hw : 4, 8)));

    auto worker_fn = [&]() {
        for (;;) {
            const size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
            if (idx >= tasks.size()) break;
            const Task& t = tasks[idx];
            if (t.kind == Task::kKv) {
                const auto& buf = t.is_v ? context.kv_v[t.layer] : context.kv_k[t.layer];
                const auto* src = reinterpret_cast<const uint16_t*>(buf.data());
                auto* dst = reinterpret_cast<uint16_t*>(t.dst);
                if (bf16_kv) {
                    if (!check_bf16_finite(src, kv_elements)) {
                        finite_ok.store(false, std::memory_order_relaxed);
                        continue;
                    }
                    std::memcpy(dst, src, kv_elements * sizeof(uint16_t));
                } else {
                    if (!convert_bf16_to_f16(src, dst, kv_elements)) {
                        finite_ok.store(false, std::memory_order_relaxed);
                    }
                }
            } else {
                const size_t r_idx = reinterpret_cast<size_t>(t.dst);
                const auto* words = reinterpret_cast<const uint16_t*>(context.state[t.layer].data());
                auto* conv_dst = reinterpret_cast<float*>(conv_base + r_idx * conv_block_bytes + 12);
                for (size_t ch = 0; ch < kChannels; ++ch) {
                    const size_t src_ch = c_order[ch];
                    for (size_t k = 0; k < kKernel; ++k) {
                        const uint16_t w = words[k * kChannels + src_ch];
                        if ((w & 0x7F80u) == 0x7F80u) {
                            finite_ok.store(false, std::memory_order_relaxed);
                            continue;
                        }
                        conv_dst[ch * kKernel + k] = bf16_word_to_f32(w);
                    }
                }

                const auto* gdn_src = reinterpret_cast<const float*>(words + conv_elements);
                auto* gdn_dst = reinterpret_cast<float*>(gdn_base + r_idx * gdn_block_bytes + 12);
                for (size_t h = 0; h < kValueHeads; ++h) {
                    const float* head_src = gdn_src + v_order[h] * kHeadDim * kHeadDim;
                    float* head_dst = gdn_dst + h * kHeadDim * kHeadDim;
                    for (size_t r0 = 0; r0 < kHeadDim; r0 += 16) {
                        for (size_t c0 = 0; c0 < kHeadDim; c0 += 16) {
                            for (size_t r = r0; r < r0 + 16; ++r) {
                                for (size_t c = c0; c < c0 + 16; ++c) {
                                    const float val = head_src[c * kHeadDim + r];
                                    uint32_t bits = 0;
                                    std::memcpy(&bits, &val, sizeof(bits));
                                    if ((bits & 0x7F800000u) == 0x7F800000u) {
                                        finite_ok.store(false, std::memory_order_relaxed);
                                        continue;
                                    }
                                    head_dst[r * kHeadDim + c] = val;
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(n_threads - 1);
    for (size_t i = 1; i < n_threads; ++i) pool.emplace_back(worker_fn);
    worker_fn();
    for (auto& th : pool) th.join();

    mapped.close();
    return finite_ok.load(std::memory_order_relaxed);
}

static std::string bridge_format() {
    const char* env = std::getenv("FLM_BRIDGE_FORMAT");
    return env ? std::string(env) : std::string("flm2");
}

static bool prefix_cache_enabled() {
    const char* env = std::getenv("FLM_BRIDGE_PREFIX_CACHE");
    return env && std::strcmp(env, "1") == 0;
}

struct NpuPrefixCache {
    static constexpr size_t kMaxSlots = 2;

    struct Slot {
        std::unique_ptr<flm_state, void (*)(flm_state*)> state;
        std::vector<int> tokens;
        uint64_t stamp = 0;

        explicit Slot(void (*free_fn)(flm_state*)) : state(nullptr, free_fn) {}
    };

    Slot slots[kMaxSlots];
    std::vector<int> live_tokens;
    uint64_t clock = 0;

    explicit NpuPrefixCache(const flm_state_api* api)
        : slots{Slot(api->state_free), Slot(api->state_free)} {}

    void clear(causal_lm* engine) {
        engine->clear_context();
        live_tokens.clear();
        for (auto& slot : slots) {
            slot.tokens.clear();
            slot.stamp = 0;
        }
    }
};

static void process_request(causal_lm* engine, const flm_state_api* api,
                            const std::filesystem::path& work,
                            NpuPrefixCache& npu_cache) {
    std::vector<int> tokens;
    {
        const auto path = work / "in-flight.tokens";
        const auto bytes = std::filesystem::file_size(path);
        if (bytes < sizeof(int) || bytes % sizeof(int) || bytes > 32768 * sizeof(int)) {
            throw std::runtime_error("invalid token file length");
        }
        std::ifstream input(path, std::ios::binary);
        tokens.resize(bytes / sizeof(int));
        input.read(reinterpret_cast<char*>(tokens.data()), bytes);
        if (!input) throw std::runtime_error("could not read token IDs");
    }

    const auto start = Clock::now();
    const bool use_cache = prefix_cache_enabled();
    size_t resume_from = 0;
    if (!use_cache) {
        npu_cache.live_tokens.clear();
        engine->clear_context();
    } else {
        if (!npu_cache.live_tokens.empty() && npu_cache.live_tokens.size() < tokens.size() &&
            engine->get_current_context_length() == static_cast<int>(npu_cache.live_tokens.size()) &&
            std::equal(npu_cache.live_tokens.begin(), npu_cache.live_tokens.end(), tokens.begin())) {
            resume_from = npu_cache.live_tokens.size();
        }
        NpuPrefixCache::Slot* best_slot = nullptr;
        for (auto& slot : npu_cache.slots) {
            if (slot.tokens.empty() || slot.tokens.size() >= tokens.size() || slot.tokens.size() <= resume_from) {
                continue;
            }
            if (std::equal(slot.tokens.begin(), slot.tokens.end(), tokens.begin())) {
                if (!best_slot || slot.tokens.size() > best_slot->tokens.size()) {
                    best_slot = &slot;
                }
            }
        }
        if (best_slot && best_slot->state) {
            if (api->state_write(engine, best_slot->state.get()) == static_cast<int>(best_slot->tokens.size())) {
                resume_from = best_slot->tokens.size();
                best_slot->stamp = ++npu_cache.clock;
            } else {
                npu_cache.clear(engine);
                resume_from = 0;
            }
        } else {
            if (resume_from > 0) {
                for (auto& slot : npu_cache.slots) {
                    if (slot.tokens == npu_cache.live_tokens) {
                        slot.stamp = ++npu_cache.clock;
                    }
                }
            } else {
                engine->clear_context();
            }
        }
    }

    npu_cache.live_tokens.clear();
    constexpr size_t prefill_chunk = 4096;
    for (size_t begin = resume_from; begin < tokens.size(); begin += prefill_chunk) {
        const size_t end = std::min(tokens.size(), begin + prefill_chunk);
        std::vector<int> part(tokens.begin() + begin, tokens.begin() + end);
        engine->prefill(part, nullptr);
    }
    if (use_cache) {
        npu_cache.live_tokens = tokens;
    }
    const auto prefill_finished = Clock::now();
    const double prefill_s = std::chrono::duration<double>(prefill_finished - start).count();

    NpuPrefixCache::Slot* dst = &npu_cache.slots[0];
    if (use_cache) {
        dst = nullptr;
        for (auto& slot : npu_cache.slots) {
            if (slot.tokens == tokens) {
                dst = &slot;
                break;
            }
            if (slot.tokens.empty()) {
                dst = &slot;
                break;
            }
            if (!dst || slot.stamp < dst->stamp) {
                dst = &slot;
            }
        }
        if (!dst) dst = &npu_cache.slots[0];
    }
    dst->tokens.clear();
    dst->stamp = 0;
    if (!dst->state) {
        dst->state.reset(api->state_new(engine));
    }
    if (!dst->state || api->state_read(engine, dst->state.get(), 0) != static_cast<int>(tokens.size())) {
        throw std::runtime_error("FastFlowLM did not export the complete prefix");
    }
    const auto& context = *reinterpret_cast<const hybrid_engine_state*>(dst->state.get());
    if (!context.filled || context.kv_from != 0 || context.state.size() != kLayerCount ||
        context.kv_k.size() != kLayerCount || context.kv_v.size() != kLayerCount) {
        throw std::runtime_error("unexpected Qwen3.5-4B snapshot layout");
    }

    const std::string fmt = bridge_format();
    if (fmt == "vulkan-f16" || fmt == "vulkan-bf16") {
        const bool bf16_kv = (fmt == "vulkan-bf16");
        const auto part_path = work / "vulkan.part";
        size_t total_bytes = 0;
        const bool ok = emit_vulkan_checkpoint(context, tokens, part_path, bf16_kv, total_bytes);
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(part_path, ec);
            throw std::runtime_error("FastFlowLM state contains NaN or Inf");
        }
        if (use_cache) {
            dst->tokens = tokens;
            dst->stamp = ++npu_cache.clock;
        }
        const double snapshot_s = seconds(prefill_finished);
        char meta_buf[320];
        std::snprintf(meta_buf, sizeof(meta_buf),
                      "{\"npu_prefill_tokens\":%zu,\"npu_cached_tokens\":%zu,"
                      "\"prefill_s\":%.9f,\"snapshot_s\":%.9f,"
                      "\"checkpoint_bytes\":%zu,\"kv_type\":\"%s\"}",
                      tokens.size(), resume_from, prefill_s, snapshot_s, total_bytes, bf16_kv ? "bf16" : "f16");
        publish_text(work / "meta.json", meta_buf);
        std::filesystem::rename(part_path, work / "vulkan.bin");
        std::fprintf(stderr, "BRIDGE exported %zu NPU tokens (%s, cached %zu) in %.3fs, direct+write %.3fs\n",
                     tokens.size(), bf16_kv ? "bf16" : "f16", resume_from, prefill_s, snapshot_s);
        return;
    }

    double flm2_snapshot_s = 0.0;
    {
        std::ofstream output(work / "state.part", std::ios::binary);
        write_value(output, kFlmSnapshotMagic);
        write_value(output, uint32_t(context.context_length));
        write_value(output, uint32_t(context.general_token_idx));
        write_value(output, uint32_t(context.state.size()));
        write_value(output, prefill_s);
        const auto snapshot_offset = output.tellp();
        write_value(output, 0.0);
        for (size_t layer = 0; layer < context.state.size(); ++layer) {
            write_buffer(output, context.state[layer]);
            write_buffer(output, context.kv_k[layer]);
            write_buffer(output, context.kv_v[layer]);
        }
        output.flush();
        if (!output) throw std::runtime_error("could not save FastFlowLM state");
        flm2_snapshot_s = seconds(prefill_finished);
        output.seekp(snapshot_offset);
        write_value(output, flm2_snapshot_s);
        output.close();
        if (!output) throw std::runtime_error("could not save FastFlowLM state");
    }
    if (use_cache) {
        dst->tokens = tokens;
        dst->stamp = ++npu_cache.clock;
    }
    char meta_buf[256];
    std::snprintf(meta_buf, sizeof(meta_buf),
                  "{\"npu_prefill_tokens\":%zu,\"npu_cached_tokens\":%zu,"
                  "\"prefill_s\":%.9f,\"snapshot_s\":%.9f}",
                  tokens.size(), resume_from, prefill_s, flm2_snapshot_s);
    publish_text(work / "meta.json", meta_buf);
    std::filesystem::rename(work / "state.part", work / "state.bin");
    std::fprintf(stderr, "BRIDGE exported %zu NPU tokens in %.3fs, snapshot+write %.3fs\n",
                 tokens.size(), prefill_s, flm2_snapshot_s);
}

static std::string format_request_error(const char* detail) {
    if (!detail || !*detail) return "FastFlowLM failed to export the state. See fastflowlm.log.";
    std::string safe;
    safe.reserve(std::strlen(detail));
    for (const char* p = detail; *p; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        safe.push_back(c >= 0x20 && c <= 0x7Eu ? static_cast<char>(c) : '?');
    }
    if (safe.empty()) return "FastFlowLM failed to export the state. See fastflowlm.log.";
    return "FastFlowLM failed to export the state: " + safe + ". See fastflowlm.log.";
}

static void serve(causal_lm* engine, const flm_state_api* api, const std::filesystem::path& work) {
    if (api->version != 1) throw std::runtime_error("unrecognized FastFlowLM state API");
    NpuPrefixCache npu_cache(api);
    publish_text(work / "attached", "2");
    for (;;) {
        std::error_code ec;
        if (std::filesystem::exists(work / "quit", ec) && !ec) break;
        try {
            std::filesystem::directory_iterator it(work, ec);
            if (!ec) {
                for (const auto& entry : it) {
                    const auto& request = entry.path();
                    if (request.filename().native().find(std::filesystem::path("request-").native()) != 0) continue;
                    if (std::filesystem::exists(work / "quit", ec) && !ec) break;

                    std::error_code rename_ec;
                    std::filesystem::rename(request / "request.tokens", request / "in-flight.tokens", rename_ec);
                    if (rename_ec) continue;
                    try {
                        process_request(engine, api, request, npu_cache);
                    } catch (const std::exception& e) {
                        npu_cache.live_tokens.clear();
                        std::fprintf(stderr, "BRIDGE_NPU_ERROR %s\n", e.what());
                        std::fflush(stderr);
                        for (const char* part : {"vulkan.part", "state.part", "meta.json.part"}) {
                            cleanup_partial_file(request / part);
                        }
                        try {
                            publish_text(request / "error", format_request_error(e.what()));
                        } catch (const std::exception&) {
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            npu_cache.live_tokens.clear();
            std::fprintf(stderr, "BRIDGE_NPU_ERROR %s\n", e.what());
            std::fflush(stderr);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    publish_text(work / "stopped", "");
}

static void attach(causal_lm* engine, const flm_state_api* api) {
    if (!api) return;
#ifdef _WIN32
    const auto* directory = _wgetenv(L"FLM_BRIDGE_DIRECTORY");
    if (directory) serve(engine, api, directory);
#else
    const auto* directory = std::getenv("FLM_BRIDGE_DIRECTORY");
    if (directory) serve(engine, api, directory);
#endif
}

} // namespace ryzen_bridge

#ifndef RYZEN_BRIDGE_EMBEDDED
extern "C" const flm_state_api* qwen3_5vl_state_api(void* engine) {
    using StateApi = const flm_state_api* (*)(void*);
    static const auto real_api = reinterpret_cast<StateApi>(dlsym(RTLD_NEXT, "qwen3_5vl_state_api"));
    if (!real_api) {
        std::fputs("BRIDGE_NPU_ERROR could not resolve qwen3_5vl_state_api\n", stderr);
        std::abort();
    }
    const auto* api = real_api(engine);
    try {
        ryzen_bridge::attach(static_cast<causal_lm*>(engine), api);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "BRIDGE_NPU_ERROR %s\n", e.what());
        std::abort();
    }
    return api;
}
#endif

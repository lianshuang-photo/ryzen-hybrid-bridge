#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

using bf16 = uint16_t;

template <class T>
class buffer {
public:
    buffer() = default;
    explicit buffer(size_t count) : data_(count, T{}) {}

    size_t size() const { return data_.size(); }
    const T* data() const { return data_.data(); }
    T* data() { return data_.data(); }

    void resize(size_t n) { data_.resize(n, T{}); }

private:
    std::vector<T> data_;
};

struct causal_lm {
    virtual ~causal_lm() = default;
    virtual void clear_context() = 0;
    virtual void prefill(std::vector<int>& ids, void* payload) = 0;
    virtual int get_current_context_length() = 0;
};

struct flm_state {};

struct flm_state_api {
    uint32_t version = 1;
    uint32_t struct_size = sizeof(flm_state_api);
    flm_state* (*state_new)(void* engine) = nullptr;
    void (*state_free)(flm_state* state) = nullptr;
    int (*state_read)(void* engine, flm_state* state, int kv_from) = nullptr;
    int (*state_write)(void* engine, const flm_state* state) = nullptr;
    int (*state_write_kv)(void* engine, const flm_state* state) = nullptr;
    int (*state_context_length)(const flm_state* state) = nullptr;
    int (*state_kv_from)(const flm_state* state) = nullptr;
    size_t (*state_estimate_bytes)(const flm_state* state, int length, int from) = nullptr;
};

struct hybrid_engine_state {
    bool filled = false;
    int context_length = 0;
    int kv_from = 0;
    int general_token_idx = 0;
    std::vector<buffer<bf16>> state;
    std::vector<buffer<bf16>> kv_k;
    std::vector<buffer<bf16>> kv_v;
};

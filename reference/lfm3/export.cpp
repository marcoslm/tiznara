// Reference only: export the pinned GGUF's CPU graph, not Tiznara's implementation.
#include "llama.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

constexpr int vocab_size = 128000;
constexpr int requested_context = 128;
constexpr int greedy_limit = 8;
constexpr const char * prompt = "Once upon a time";

static void expect(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

static void memory(const char * phase) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX m = {};
    m.cb = sizeof(m);
    expect(GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&m), m.cb), "GetProcessMemoryInfo");
    std::cerr << "MEM " << phase << " private=" << m.PrivateUsage << " peak_private=" << m.PeakPagefileUsage
              << " working_set=" << m.WorkingSetSize << " peak_working_set=" << m.PeakWorkingSetSize << '\n';
#else
    (void) phase;
#endif
}

static void bytes(std::ostream & out, const void * data, size_t size) {
    out.write(static_cast<const char *>(data), size);
    expect(out.good(), "cannot write reference");
}

static void u32(std::ostream & out, uint32_t n) { bytes(out, &n, sizeof(n)); }

static void json_string(std::ostream & out, const std::string & value) {
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c) << std::dec;
        else out << c;
    }
    out << '"';
}

static void json_ids(std::ostream & out, const std::vector<llama_token> & ids) {
    out << '[';
    for (size_t i = 0; i < ids.size(); ++i) out << (i ? ", " : "") << ids[i];
    out << ']';
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool special) {
    std::vector<llama_token> result(text.size() + 8);
    int n = llama_tokenize(vocab, text.data(), int(text.size()), result.data(), int(result.size()), true, special);
    expect(n >= 0, "tokenizer result exceeds buffer");
    result.resize(n);
    return result;
}

static std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & ids, bool special = false) {
    std::string text(4096, '\0');
    int n = llama_detokenize(vocab, ids.data(), int(ids.size()), text.data(), int(text.size()), false, special);
    expect(n >= 0 && n <= int(text.size()), "detokenizer result exceeds buffer");
    text.resize(n);
    return text;
}

struct Trace {
    std::ostream & out;
    int pos = -1;
    bool ok = true;
    unsigned count = 0;
};

static bool is_layer_output(const std::string & name) { return name.rfind("l_out-", 0) == 0; }

static std::string target(const ggml_tensor * t) {
    const std::string name = t->name;
    static const std::array<const char *, 23> names = {{
        "model.embed_tokens", "result_norm", "model.layers.{}.operator_norm-0",
        "model.layers.{}.conv.in_proj-0", "model.layers.{}.conv.conv-0", "model.layers.{}.conv.out_proj-0",
        "model.layers.{}.post_operator_norm-0", "model.layers.{}.ffn_norm-0", "model.layers.{}.post_ffn_norm-0",
        "model.layers.{}.operator_norm-2", "model.layers.{}.operator_norm-4",
        "model.layers.{}.self_attn.q_layernorm-2", "model.layers.{}.self_attn.k_layernorm-2",
        "model.layers.{}.self_attn.q_layernorm-4", "model.layers.{}.self_attn.k_layernorm-4",
        "attn_out-2", "attn_out-4", "model.layers.{}.self_attn.gate-2", "model.layers.{}.self_attn.gate-4",
        "model.layers.{}.self_attn.out_proj-2", "model.layers.{}.self_attn.out_proj-4",
        "model.layers.{}.post_operator_norm-2", "model.layers.{}.post_operator_norm-4",
    }};
    if (is_layer_output(name) || std::find(names.begin(), names.end(), name) != names.end()) return name;
    if (t->op == GGML_OP_ROPE && t->src[0]) {
        const std::string src = t->src[0]->name;
        for (auto n : {"2", "4"}) {
            if (src == std::string("model.layers.{}.self_attn.q_layernorm-") + n) return std::string("rope_q-") + n;
            if (src == std::string("model.layers.{}.self_attn.k_layernorm-") + n) return std::string("rope_k-") + n;
        }
    }
    return {};
}

static void tensor(Trace & trace, const std::string & name, const ggml_tensor * t) {
    expect(t && t->type == GGML_TYPE_F32 && ggml_nelements(t) <= 16384, "unexpected traced shape or type");
    std::vector<uint8_t> payload(ggml_nbytes(t));
    ggml_backend_tensor_get(t, payload.data(), 0, payload.size());
    u32(trace.out, trace.pos);
    u32(trace.out, uint32_t(name.size()));
    bytes(trace.out, name.data(), name.size());
    for (auto n : t->ne) u32(trace.out, uint32_t(n));
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    float v;
                    std::memcpy(&v, payload.data() + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3], sizeof(v));
                    expect(std::isfinite(v), "non-finite observed activation");
                    bytes(trace.out, &v, sizeof(v));
                }
    ++trace.count;
}

static bool observe(ggml_tensor * t, bool ask, void * user) {
    auto & trace = *static_cast<Trace *>(user);
    if (trace.pos < 0) return !ask;
    const auto name = target(t);
    if (ask) return !name.empty();
    if (name.empty()) return true;
    try {
        tensor(trace, name, t);
        if (name == "model.layers.{}.conv.conv-0") tensor(trace, "conv_context-0", t->src[0]);
        return true;
    } catch (const std::exception & ex) {
        std::cerr << name << ": " << ex.what() << '\n';
        trace.ok = false;
        return false;
    }
}

static const float * step(llama_context * ctx, llama_batch_ext * batch, llama_token id, llama_pos pos) {
    llama_batch_ext_clear(batch);
    const int row = llama_batch_ext_add_token(batch, 0, id);
    expect(row >= 0 && llama_batch_ext_set_pos(batch, row, &pos) &&
           llama_batch_ext_set_output_logits(batch, row, true), "cannot build one-token batch");
    expect(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
    const float * logits = llama_get_logits_ith(ctx, row);
    expect(logits && std::all_of(logits, logits + vocab_size, [](float v) { return std::isfinite(v); }), "invalid logits");
    return logits;
}

static std::vector<llama_token> generate(llama_context * ctx, llama_batch_ext * batch,
                                         const llama_vocab * vocab, llama_token id, int prompt_size) {
    std::vector<llama_token> result;
    while (result.size() < greedy_limit) {
        result.push_back(id);
        if (llama_vocab_is_eog(vocab, id) || result.size() == greedy_limit) break;
        const auto * logits = step(ctx, batch, id, prompt_size + int(result.size()) - 1);
        id = llama_token(std::max_element(logits, logits + vocab_size) - logits);
    }
    return result;
}

// Absolute data offset audited in this specific GGUF; row = eight 210-byte blocks.
constexpr uint64_t embedding_offset = 8255776;
constexpr size_t block_bytes = 210, values = 256, blocks_per_row = 8;

static auto q6k_decoder() {
    const auto * trait = ggml_get_type_traits(GGML_TYPE_Q6_K);
    expect(trait && trait->to_float && trait->type_size == block_bytes && trait->blck_size == values, "Q6_K layout changed");
    return trait->to_float;
}

static void export_q6k(const char * model_path, const std::string & output) {
    auto decode = q6k_decoder();
    std::ifstream file(model_path, std::ios::binary);
    std::ofstream out(output, std::ios::binary);
    bytes(out, "Q6KR", 4);
    u32(out, 1);
    u32(out, 3);
    const uint32_t examples[][2] = {{0, 0}, {124894, 7}, {127999, 7}};
    for (const auto & item : examples) {
        alignas(16) uint8_t block[block_bytes];
        float unpacked[values];
        file.seekg(embedding_offset + (uint64_t(item[0]) * blocks_per_row + item[1]) * block_bytes);
        expect(bool(file.read(reinterpret_cast<char *>(block), sizeof(block))), "cannot read Q6_K block");
        decode(block, unpacked, values);
        u32(out, item[0]); u32(out, item[1]);
        bytes(out, block, sizeof(block)); bytes(out, unpacked, sizeof(unpacked));
    }
    out.close();
    expect(out.good(), "cannot close Q6_K fixture");
}

static void export_q6k_rows(const char * model_path, const std::string & output) {
    constexpr uint32_t first_row = 124893, rows = 2;
    auto decode = q6k_decoder();
    std::ifstream file(model_path, std::ios::binary);
    std::ofstream out(output, std::ios::binary);
    bytes(out, "Q6RR", 4);
    u32(out, 1);
    u32(out, first_row);
    u32(out, rows);
    u32(out, values * blocks_per_row);
    alignas(16) uint8_t packed[rows * block_bytes * blocks_per_row];
    float unpacked[rows * values * blocks_per_row];
    file.seekg(embedding_offset + uint64_t(first_row) * block_bytes * blocks_per_row);
    expect(bool(file.read(reinterpret_cast<char *>(packed), sizeof(packed))), "cannot read Q6_K rows");
    decode(packed, unpacked, std::size(unpacked));
    bytes(out, packed, sizeof(packed));
    bytes(out, unpacked, sizeof(unpacked));
    out.close();
    expect(out.good(), "cannot close Q6_K rows fixture");
}

static void run(const char * model_path, const char * chat_path, const std::string & prefix) {
    using std::unique_ptr;
    const uint32_t one = 1;
    expect(*reinterpret_cast<const uint8_t *>(&one) == 1 && sizeof(float) == 4, "expected little-endian binary32");
    std::ifstream chat_file(chat_path, std::ios::binary);
    expect(chat_file.good(), "missing chat rendered from the original template");
    const std::string chat(std::istreambuf_iterator<char>(chat_file), {});
    expect(chat.find("<|startoftext|>") == 0, "unexpected chat prefix");

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE; // Resident CPU buffers; OS private commit includes the weights.
    mp.check_tensors = true;
    memory("before");
    unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(model_path, mp), llama_model_free);
    expect(bool(model) && llama_model_n_params(model.get()) == 1728801600 && llama_model_n_layer(model.get()) == 24, "unexpected model");
    memory("loaded");
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const auto bos = llama_vocab_bos(vocab), eos = llama_vocab_eos(vocab);
    expect(llama_vocab_n_tokens(vocab) == vocab_size && bos == 124894 && eos == 124900 &&
           !llama_vocab_get_add_bos(vocab) && !llama_vocab_get_add_eos(vocab), "unexpected vocabulary");
    // Fixed IDs for the numerical regression. The plain prompt has no implicit BOS.
    const std::vector<llama_token> input = {124894, 13641, 3879, 267, 893};
    auto encoded = tokenize(vocab, prompt, false);
    encoded.insert(encoded.begin(), bos);
    expect(input == encoded, "plain prompt token IDs changed");
    const auto chat_ids = tokenize(vocab, chat, true);
    const std::vector<llama_token> expected_chat = {124894, 124899, 5922, 207, 94866, 1049, 63532, 22,
                                                    124900, 207, 124899, 63514, 207, 124901, 124902};
    expect(chat_ids == expected_chat, "rendered chat token IDs changed");

    std::ofstream logits_out(prefix + "-logits.bin", std::ios::binary);
    std::ofstream states_out(prefix + "-states.bin", std::ios::binary);
    u32(logits_out, uint32_t(input.size())); u32(logits_out, vocab_size);
    bytes(states_out, "LFMT", 4); u32(states_out, 1);
    Trace trace{states_out};
    auto cp = llama_context_default_params();
    cp.n_ctx = requested_context;
    cp.n_batch = cp.n_ubatch = cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = cp.op_offload = false;
    cp.cb_eval = observe; cp.cb_eval_user_data = &trace;
    unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    expect(bool(ctx), "cannot allocate CPU context");
    memory("context");
    const auto effective_context = llama_n_ctx_seq(ctx.get());
    unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    expect(bool(batch), "cannot allocate batch");
    std::vector<llama_token> winners;
    for (size_t i = 0; i < input.size(); ++i) {
        trace.pos = int(i);
        const auto * logits = step(ctx.get(), batch.get(), input[i], int(i));
        expect(trace.ok, "trace failed");
        u32(logits_out, input[i]); bytes(logits_out, logits, vocab_size * sizeof(float));
        winners.push_back(llama_token(std::max_element(logits, logits + vocab_size) - logits));
    }
    trace.pos = -1;
    expect(trace.count >= input.size() * 24, "missing layer outputs");
    const auto greedy = generate(ctx.get(), batch.get(), vocab, winners.back(), int(input.size()));
    memory("decoded");
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    const float * chat_logits = nullptr;
    for (size_t i = 0; i < chat_ids.size(); ++i) chat_logits = step(ctx.get(), batch.get(), chat_ids[i], int(i));
    auto first_chat = llama_token(std::max_element(chat_logits, chat_logits + vocab_size) - chat_logits);
    const auto chat_greedy = generate(ctx.get(), batch.get(), vocab, first_chat, int(chat_ids.size()));
    memory("chat");
    logits_out.close(); states_out.close();
    expect(logits_out.good() && states_out.good(), "cannot close files");

    std::ofstream out(prefix + "-io.json", std::ios::binary);
    out << "{\n  \"bos\": " << bos << ",\n  \"eos\": " << eos << ",\n  \"requested_context\": " << requested_context
        << ",\n  \"effective_context\": " << effective_context << ",\n  \"prompt\": "; json_string(out, prompt);
    out << ",\n  \"input_ids\": "; json_ids(out, input);
    out << ",\n  \"next_token_argmax\": "; json_ids(out, winners);
    out << ",\n  \"greedy_ids\": "; json_ids(out, greedy);
    out << ",\n  \"greedy_text\": "; json_string(out, detokenize(vocab, greedy));
    out << ",\n  \"chat\": "; json_string(out, chat);
    out << ",\n  \"chat_ids\": "; json_ids(out, chat_ids);
    out << ",\n  \"chat_greedy_ids\": "; json_ids(out, chat_greedy);
    out << ",\n  \"chat_greedy_text\": "; json_string(out, detokenize(vocab, chat_greedy));
    out << ",\n  \"tokenizer_cases\": [\n";
    bool first = true;
    for (const std::string text : {"", "  a\tb\n", "ni\xc3\xb1o \xf0\x9f\x90\x88", "<|im_start|>"}) {
        auto ids = tokenize(vocab, text, false);
        out << (first ? "" : ",\n") << "    {\"text\": "; json_string(out, text);
        out << ", \"ids\": "; json_ids(out, ids);
        out << ", \"decoded\": "; json_string(out, detokenize(vocab, ids));
        out << '}'; first = false;
    }
    out << "\n  ],\n  \"trace_records\": " << trace.count << "\n}\n";
    out.close();
    expect(out.good(), "cannot close JSON");
    export_q6k(model_path, prefix + "-q6_k.bin");
    export_q6k_rows(model_path, prefix + "-q6_k-rows.bin");
}

static unsigned hex_digit(char c) {
    if (c >= '0' && c <= '9') return unsigned(c - '0');
    if (c >= 'a' && c <= 'f') return unsigned(c - 'a' + 10);
    throw std::runtime_error("invalid hex digit");
}

static void export_tokenizer(const char * model_path) {
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(model_path, params), llama_model_free);
    expect(bool(model), "cannot load vocabulary");
    const auto * vocab = llama_model_get_vocab(model.get());
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        expect(line.size() >= 3 && line[2] == '|' && (line.size() - 3) % 2 == 0, "invalid tokenizer request");
        expect((line[0] == '0' || line[0] == '1') && (line[1] == '0' || line[1] == '1'), "invalid tokenizer flags");
        std::string input;
        for (size_t i = 3; i < line.size(); i += 2) {
            input += char(hex_digit(line[i]) * 16 + hex_digit(line[i + 1]));
        }
        const auto ids = tokenize(vocab, input, line[0] == '1');
        for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
        std::cout << '|';
        constexpr char hex[] = "0123456789abcdef";
        for (unsigned char c : detokenize(vocab, ids, line[1] == '1')) std::cout << hex[c >> 4] << hex[c & 15];
        std::cout << '\n';
    }
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--tokenizer") == 0) {
        llama_backend_init();
        int status = 0;
        try { export_tokenizer(argv[2]); }
        catch (const std::exception & ex) { std::cerr << ex.what() << '\n'; status = 1; }
        llama_backend_free();
        return status;
    }
    if (argc == 4 && std::strcmp(argv[1], "--q6k-rows") == 0) {
        try { export_q6k_rows(argv[2], argv[3]); }
        catch (const std::exception & ex) { std::cerr << ex.what() << '\n'; return 1; }
        return 0;
    }
    if (argc != 4) {
        std::cerr << "usage: lfm3_reference --q6k-rows model.gguf output.bin\n";
        std::cerr << "usage: lfm3_reference model.gguf rendered-chat.txt output-prefix\n";
        return 2;
    }
    llama_backend_init();
    int status = 0;
    try { run(argv[1], argv[2], argv[3]); }
    catch (const std::exception & ex) { std::cerr << ex.what() << '\n'; status = 1; }
    llama_backend_free();
    return status;
}

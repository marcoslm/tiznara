/* Reference from the original GGUF, via the pinned llama.cpp C API. */
#include "llama.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char prompt[] = "Once upon a time";
static const llama_token fixed_ids[] = {1, 9038, 2501, 263, 931};
enum { positions = sizeof(fixed_ids) / sizeof(*fixed_ids), vocab_size = 32000,
       continuation = 16, block_values = 32, block_bytes = 34 };

static const float * step(struct llama_context * ctx, struct llama_batch_ext * batch,
                           llama_token token, llama_pos pos) {
    llama_batch_ext_clear(batch);
    const int32_t row = llama_batch_ext_add_token(batch, 0, token);
    if (row < 0 || !llama_batch_ext_set_pos(batch, row, &pos) ||
        !llama_batch_ext_set_output_logits(batch, row, true) ||
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return NULL;
    return llama_get_logits_ith(ctx, row);
}

/* First maximum wins; reject non-finite rows rather than writing them. */
static llama_token winner(const float * logits) {
    if (!logits) return LLAMA_TOKEN_NULL;
    llama_token best = 0;
    for (llama_token id = 0; id < vocab_size; ++id) {
        if (!isfinite(logits[id])) return LLAMA_TOKEN_NULL;
        if (logits[id] > logits[best]) best = id;
    }
    return best;
}

static void json_ids(FILE * out, const llama_token * ids, int count) {
    fputc('[', out);
    for (int i = 0; i < count; ++i) fprintf(out, "%s%d", i ? ", " : "", (int) ids[i]);
    fputc(']', out);
}

static void json_string(FILE * out, const char * bytes, int size) {
    fputc('"', out);
    for (int i = 0; i < size; ++i) {
        const unsigned char c = (unsigned char) bytes[i];
        if (c == '"' || c == '\\') fprintf(out, "\\%c", c);
        else if (c < 32) fprintf(out, "\\u%04x", (unsigned) c);
        else fputc(c, out);
    }
    fputc('"', out);
}

static bool export_model(const char * gguf, const char * binary, const char * json) {
    const int32_t endian_probe = 1;
    if (*(const unsigned char *) &endian_probe != 1 || sizeof(float) != 4) return false;
    const int32_t header[] = {positions, vocab_size};
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.check_tensors = true;
    struct llama_model * model = llama_model_load_from_file(gguf, mp);
    if (!model) return false;
    struct llama_context * ctx = NULL;
    struct llama_batch_ext * batch = NULL;
    FILE * logits_file = NULL, * text_file = NULL;
    bool ok = false;
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    llama_token input[positions];
    if (llama_vocab_n_tokens(vocab) != vocab_size ||
        llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), input, positions, true, false) != positions ||
        memcmp(input, fixed_ids, sizeof(fixed_ids)) != 0) {
        fprintf(stderr, "Unexpected tokenizer or prompt IDs\n");
        goto done;
    }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = cp.op_offload = false;
    ctx = llama_init_from_model(model, cp);
    if (!ctx || !(batch = llama_batch_ext_init(ctx))) goto done;

    logits_file = fopen(binary, "wb");
    if (!logits_file || fwrite(header, sizeof(*header), 2, logits_file) != 2) goto done;
    llama_token best[positions], generated[continuation];
    for (int i = 0; i < positions; ++i) {
        const float * logits = step(ctx, batch, fixed_ids[i], i);
        best[i] = winner(logits);
        if (best[i] == LLAMA_TOKEN_NULL ||
            fwrite(&fixed_ids[i], sizeof(fixed_ids[i]), 1, logits_file) != 1 ||
            fwrite(logits, sizeof(*logits), vocab_size, logits_file) != vocab_size) goto done;
    }

    int count = 0;
    llama_token next = best[positions - 1];
    while (count < continuation) {
        generated[count++] = next;
        if (llama_vocab_is_eog(vocab, next) || count == continuation) break;
        next = winner(step(ctx, batch, next, positions + count - 1));
        if (next == LLAMA_TOKEN_NULL) goto done;
    }
    char text[1024];
    const int32_t text_len = llama_detokenize(vocab, generated, count, text, sizeof(text), false, false);
    if (text_len < 0 || text_len > (int32_t) sizeof(text)) goto done;

    text_file = fopen(json, "wb");
    if (!text_file) goto done;
    fputs("{\n  \"prompt\": ", text_file);
    json_string(text_file, prompt, (int) strlen(prompt));
    fputs(",\n  \"input_ids\": ", text_file);
    json_ids(text_file, input, positions);
    fputs(",\n  \"next_token_argmax\": ", text_file);
    json_ids(text_file, best, positions);
    fputs(",\n  \"greedy_ids\": ", text_file);
    json_ids(text_file, generated, count);
    fputs(",\n  \"greedy_text\": ", text_file);
    json_string(text_file, text, text_len);
    fputs("\n}\n", text_file);
    ok = !ferror(text_file);

done:
    if (text_file && fclose(text_file)) ok = false;
    if (logits_file && fclose(logits_file)) ok = false;
    if (batch) llama_batch_ext_free(batch);
    if (ctx) llama_free(ctx);
    llama_model_free(model);
    return ok;
}

/* GGML supplies the expected values, independent of twinBASIC. Include signed
 * extrema, both scale signs, a subnormal scale, and a zero scale. */
static bool export_q8_blocks(const char * path) {
    static const uint16_t scales[] = {0x3800, 0xbc00, 0x0001, 0x0000};
    const struct ggml_type_traits * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    if (!traits || traits->type_size != block_bytes || traits->blck_size != block_values || !traits->to_float) return false;
    FILE * out = fopen(path, "wb");
    if (!out) return false;
    bool ok = true;
    for (size_t n = 0; n < sizeof(scales) / sizeof(*scales); ++n) {
        // Use naturally aligned storage for GGML's block_q8_0 view.
        uint16_t storage[block_bytes / 2];
        uint8_t * block = (uint8_t *) storage;
        block[0] = (uint8_t) scales[n];
        block[1] = (uint8_t) (scales[n] >> 8);
        for (int i = 0; i < block_values; ++i) block[2 + i] = (uint8_t) (i * 29 + n * 13);
        block[2] = 128;
        block[3] = 127;
        float expected[block_values];
        traits->to_float(block, expected, block_values);
        if (fwrite(block, sizeof(storage), 1, out) != 1 ||
            fwrite(expected, sizeof(expected), 1, out) != 1) {
            ok = false;
            break;
        }
    }
    return fclose(out) == 0 && ok;
}

/* Render a console sequence: omit controls and trim the dummy space after BOS. */
static bool json_sequence(FILE * out, const struct llama_vocab * vocab,
                          const llama_token * ids, int count, const char * input) {
    char text[1024];
    int used = 0;
    const llama_token bos = llama_vocab_bos(vocab);
    for (int i = 0; i < count; ++i) {
        const int32_t written = llama_token_to_piece(vocab, ids[i], text + used,
            (int32_t) sizeof(text) - used, i > 0 && ids[i - 1] == bos, false);
        if (written < 0) return false;
        used += written;
    }
    fputs("    {", out);
    if (input) {
        fputs("\"text\": ", out);
        json_string(out, input, (int) strlen(input));
        fputs(", ", out);
    }
    fputs("\"ids\": ", out);
    json_ids(out, ids, count);
    fputs(", \"decoded\": ", out);
    json_string(out, text, used);
    fputc('}', out);
    return !ferror(out);
}

static bool export_tokenizer(const char * gguf, const char * path) {
    static const char * inputs[] = {prompt, "  Once  upon", "ni\xc3\xb1o \xf0\x9f\x90\x88", ""};
    static const llama_token explicit_ids[] = {1, 0, 30143, 2, 13, 243, 162, 147, 139};
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = true;
    struct llama_model * model = llama_model_load_from_file(gguf, mp);
    if (!model) return false;
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    FILE * out = fopen(path, "wb");
    bool ok = false;
    if (!out) goto done;
    fprintf(out, "{\n  \"bos\": %d,\n  \"eos\": %d,\n  \"cases\": [\n", llama_vocab_bos(vocab), llama_vocab_eos(vocab));
    for (size_t i = 0; i < sizeof(inputs) / sizeof(*inputs); ++i) {
        llama_token ids[64];
        int count = llama_tokenize(vocab, inputs[i], (int32_t) strlen(inputs[i]), ids, 64, true, false);
        if (count < 1 || count > 64) goto done;
        if (i) fputs(",\n", out);
        if (!json_sequence(out, vocab, ids, count, inputs[i])) goto done;
    }
    fputs("\n  ],\n  \"explicit\":\n", out);
    if (!json_sequence(out, vocab, explicit_ids, sizeof(explicit_ids) / sizeof(*explicit_ids), NULL)) goto done;
    fputs("\n}\n", out);
    ok = !ferror(out);
done:
    if (out && fclose(out)) ok = false;
    llama_model_free(model);
    return ok;
}

int main(int argc, char ** argv) {
    const bool tokenizer = argc == 4 && !strcmp(argv[1], "--tokens");
    if (argc != 5 && !tokenizer) {
        fprintf(stderr, "usage: stories15m_reference model.gguf logits.bin greedy.json q8_0-blocks.bin\n"
                        "       stories15m_reference --tokens model.gguf tokens.json\n");
        return 2;
    }
    llama_backend_init();
    const bool ok = tokenizer ? export_tokenizer(argv[2], argv[3]) :
        export_model(argv[1], argv[2], argv[3]) && export_q8_blocks(argv[4]);
    llama_backend_free();
    if (!ok) fprintf(stderr, "Reference export failed\n");
    return ok ? 0 : 1;
}

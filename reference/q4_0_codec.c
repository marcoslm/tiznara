/* Build against ggml-base at bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4. */
#include "ggml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[1], "pack") && strcmp(argv[1], "unpack"))) {
        fprintf(stderr, "usage: q4_0_codec pack|unpack input output\n");
        return 2;
    }
    const int pack = !strcmp(argv[1], "pack");
    const struct ggml_type_traits *traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
    const size_t raw_block = (size_t) traits->blck_size * sizeof(float);
    const size_t packed_block = traits->type_size;
    const size_t in_block = pack ? raw_block : packed_block;
    const size_t out_block = pack ? packed_block : raw_block;
    FILE *in = fopen(argv[2], "rb");
    FILE *out = NULL;
    void *src = NULL, *dst = NULL;
    int ok = 0;
    if (!in || fseek(in, 0, SEEK_END)) goto done;
    long size = ftell(in);
    if (size <= 0 || size % in_block || fseek(in, 0, SEEK_SET)) goto done;
    size_t blocks = size / in_block;
    int64_t count = blocks * traits->blck_size;
    src = malloc(size);
    dst = malloc(blocks * out_block);
    if (!src || !dst || fread(src, 1, size, in) != (size_t) size) goto done;
    if (pack) {
        if (ggml_quantize_chunk(GGML_TYPE_Q4_0, src, dst, 0, 1, count, NULL) != blocks * out_block) goto done;
    } else {
        traits->to_float(src, dst, count);
    }
    out = fopen(argv[3], "wb");
    ok = out && fwrite(dst, out_block, blocks, out) == blocks;
done:
    if (out && fclose(out)) ok = 0;
    if (in) fclose(in);
    free(src);
    free(dst);
    if (!ok) fprintf(stderr, "Q4_0 conversion failed\n");
    return ok ? 0 : 1;
}

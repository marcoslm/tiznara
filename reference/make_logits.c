/* Compile with llama2.c's run.c, win.h and win.c at revision 2fbf705.
 * cl /nologo /fp:precise /I path-to-llama2.c make_logits.c path-to-llama2.c\win.c
 * make_logits.exe stories260K.bin stories260K-logits.bin
 */
#define TESTING
#include "run.c"

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: make_logits checkpoint output\n");
        return 2;
    }

    Transformer model;
    build_transformer(&model, argv[1]);
    FILE *output = fopen(argv[2], "wb");
    if (!output) {
        perror(argv[2]);
        free_transformer(&model);
        return 1;
    }

    const int positions = 8;
    const int vocab = model.config.vocab_size;
    int ok = model.config.seq_len >= positions;
    ok = ok && fwrite(&positions, sizeof positions, 1, output) == 1;
    ok = ok && fwrite(&vocab, sizeof vocab, 1, output) == 1;

    int token = 1;  /* BOS */
    for (int pos = 0; ok && pos < positions; ++pos) {
        float *logits = forward(&model, token, pos);
        int next = 0;
        for (int id = 1; id < vocab; ++id) {
            if (logits[id] > logits[next]) next = id;
        }
        ok = fwrite(&token, sizeof token, 1, output) == 1
          && fwrite(logits, sizeof *logits, vocab, output) == vocab;
        printf("Pos %d | entra %d | predice %d\n", pos, token, next);
        token = next;
    }

    int close_status = fclose(output);
    free_transformer(&model);
    return ok && !close_status ? 0 : 1;
}

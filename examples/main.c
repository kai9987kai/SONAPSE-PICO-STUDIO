#include "pico_plugin.h"
#include <stdio.h>

/* Static allocation keeps model metadata, recurrent state, scratch and I/O
   off the stack. Replace the two diagnostic observations with a real sensor. */
static studio_session_t session;
static float obs[STUDIO_INPUT], logits[STUDIO_OUTPUT];

int main(void) {
    int rc = studio_init(&session);
    if (rc) { fprintf(stderr, "load failed (%d)\n", rc); return 1; }
    fprintf(stderr, "ROM %zu B, session %zu B, I/O %zu B, stack excluded\n",
            (size_t)STUDIO_FILE_BYTES, sizeof session, sizeof obs + sizeof logits);
    for (int t = 0; t < 2; ++t) {
        for (int i = 0; i < STUDIO_INPUT; ++i) obs[i] = (float)t;
        int a = studio_step(&session, obs, STUDIO_INPUT, logits, STUDIO_OUTPUT);
        if (a < 0) { fprintf(stderr, "step failed (%d)\n", a); return 2; }
        printf("%d", a);
        for (int i = 0; i < STUDIO_OUTPUT; ++i) printf(" %.9g", (double)logits[i]);
        putchar('\n');
    }
    pico_model_free(&session.model);
    return 0;
}

/* Build exactly this translation unit with the model definition. */
#define STUDIO_DEFINE_MODEL
#include "pico_plugin.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int studio_input(void) { return STUDIO_INPUT; }
int studio_output(void) { return STUDIO_OUTPUT; }

int studio_init(studio_session_t *s) {
    if (!s) return PICO_ERR_ARG;
    pico_static_requirements_t req;
    int rc = pico_plan_buffer_static_mode(studio_file, sizeof studio_file, PICO_MODE_ROM, 1, &req);
    if (rc) return rc;
    if (req.tensor_count != STUDIO_TENSORS || req.edge_count != STUDIO_EDGES ||
        req.state_floats != STUDIO_STATE || req.compact_scratch_floats != STUDIO_SCRATCH ||
        req.vector_floats != STUDIO_VECTORS || req.input_floats != STUDIO_INPUT ||
        req.output_floats != STUDIO_OUTPUT) return PICO_ERR_MODEL_MISMATCH;
    pico_model_storage_t storage = {0};
    storage.tensors = s->tensors;
    storage.tensor_capacity = STUDIO_TENSORS;
#if STUDIO_EDGES
    storage.edge_capacity = STUDIO_EDGES;
    storage.edges = s->edges;
    storage.blocks = s->blocks;
#endif
#if STUDIO_VECTORS
    storage.vector_capacity = STUDIO_VECTORS;
    storage.vectors = s->vectors;
#endif
    studio_reset(s);
    return pico_load_buffer_static_mode(studio_file, sizeof studio_file, PICO_MODE_ROM, 1, &storage, &s->model);
}

void studio_reset(studio_session_t *s) {
    if (s) memset(s->state, 0, sizeof s->state);
}

int studio_step(studio_session_t *s, const float *x, int n, float *y, int m) {
    if (!s || !x || !y || n != STUDIO_INPUT || m != STUDIO_OUTPUT) return PICO_ERR_ARG;
    for (int i = 0; i < n; ++i) if (!isfinite(x[i])) return PICO_ERR_ARG;
    int action = -1;
    pico_session_sequence_t request = {s->state, STUDIO_STATE, x, 1, &action, y};
    int rc = pico_model_run_session_batch_compact(&s->model, s->scratch, STUDIO_SCRATCH, &request, 1);
    if (rc) return rc;
    for (int i = 0; i < m; ++i) {
        if (!isfinite(y[i])) { studio_reset(s); return PICO_ERR_FORMAT; }
    }
    return action;
}

#ifndef STUDIO_NO_HEAP
studio_session_t *studio_create(void) {
    studio_session_t *s = malloc(sizeof *s);
    if (studio_init(s) != PICO_OK) { free(s); return NULL; }
    return s;
}

void studio_destroy(studio_session_t *s) {
    if (s) pico_model_free(&s->model);
    free(s);
}
#endif

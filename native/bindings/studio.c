/* A module instance owns one immutable model, a session pool and one worker.
 * SPDX-License-Identifier: MIT
 */
#include "pico_runtime.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define EXPOSE(name) __attribute__((export_name(#name)))
#define MAX_SESSIONS 4096u
#define MAX_FILE (8u * 1024u * 1024u)
#define BAD_NUMBER (-9)
static pico_model_t model;
static uint8_t *file, *checkpoint;
static float *states, *scratch, *input, *output;
static size_t length, count, width, scratch_len, checkpoint_len, static_bytes;
static int compact;

EXPOSE(reserve) uint8_t *reserve(size_t n) {
    if (!n || n > MAX_FILE || file) return NULL;
    length = n;
    return file = malloc(n);
}

EXPOSE(load) int load(unsigned mode, int small, size_t n) {
    if (!file || count || !n || n > MAX_SESSIONS || mode > PICO_MODE_ROM ||
        (small != 0 && small != 1)) return PICO_ERR_ARG;
    count = n;
    compact = small;
    pico_status_t rc = pico_load_buffer_borrowed(file, length, (pico_mode_t)mode, 1, &model);
    if (rc) return rc;
    if (mode >= PICO_MODE_MMAP_STREAM) {
        pico_static_requirements_t plan;
        /* The loader already verified the immutable buffer. */
        rc = pico_plan_buffer_static_mode(file, length, (pico_mode_t)mode, 0, &plan);
        if (rc) return rc;
        rc = pico_static_memory_bytes(&plan, count, 1, compact, &static_bytes);
        if (rc) return rc;
    } else {
        /* FP32 and packed never borrow their source bytes. */
        free(file);
        file = NULL;
    }
    width = pico_model_state_dim(&model);
    scratch_len = compact ? pico_model_compact_scratch_floats(&model)
                          : pico_model_scratch_floats(&model);
    checkpoint_len = pico_model_checkpoint_size(&model);
    if (!width || !scratch_len || !checkpoint_len || width > SIZE_MAX / sizeof(float) / count)
        return PICO_ERR_FORMAT;
    states = calloc(count * width, sizeof(float));
    scratch = calloc(scratch_len, sizeof(float));
    input = calloc(model.in_dim, sizeof(float));
    output = calloc(model.out_dim, sizeof(float));
    checkpoint = malloc(checkpoint_len);
    return states && scratch && input && output && checkpoint ? PICO_OK : PICO_ERR_NOMEM;
}

EXPOSE(in_ptr) float *in_ptr(void) { return input; }
EXPOSE(out_ptr) float *out_ptr(void) { return output; }
EXPOSE(cp_ptr) uint8_t *cp_ptr(void) { return checkpoint; }
EXPOSE(state_ptr) float *state_ptr(size_t s) { return s < count ? states + width * s : NULL; }
EXPOSE(in_dim) size_t in_dim(void) { return model.in_dim; }
EXPOSE(out_dim) size_t out_dim(void) { return model.out_dim; }
EXPOSE(hidden) size_t hidden(void) { return width; }
EXPOSE(kind) int kind(void) { return model.kind; }
EXPOSE(standard_bytes) size_t standard_bytes(void) { return sizeof(float) * pico_model_scratch_floats(&model); }
EXPOSE(compact_bytes) size_t compact_bytes(void) { return sizeof(float) * pico_model_compact_scratch_floats(&model); }
EXPOSE(cp_bytes) size_t cp_bytes(void) { return checkpoint_len; }
EXPOSE(weight_bytes) size_t weight_bytes(void) { return pico_model_weight_bytes(&model); }
EXPOSE(plan_bytes) size_t plan_bytes(void) { return static_bytes; }
EXPOSE(metadata_bytes) size_t metadata_bytes(void) {
    return sizeof(model) + model.n_tensors * sizeof(pico_tensor_t)
        + model.n_edges * (sizeof(pico_edge_t) + sizeof(pico_tensor_t *));
}
EXPOSE(simd) int simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

static int finite_vector(const float *v, size_t n) {
    for (size_t i = 0; i < n; i++) if (!isfinite(v[i])) return 0;
    return 1;
}

EXPOSE(step) int step(size_t s) {
    float *h = state_ptr(s);
    if (!h) return PICO_ERR_ARG;
    /* Work in the unused, aligned checkpoint buffer to commit only finite
     * results. A checkpoint is copied out to JS before it can be reused. */
    float *next = (float *)checkpoint;
    memcpy(next, h, width * sizeof(float));
    int action;
    const pico_session_sequence_t seq = {next, width, input, 1, &action, output};
    pico_status_t rc = compact
        ? pico_model_run_session_batch_compact(&model, scratch, scratch_len, &seq, 1)
        : pico_model_run_session_batch(&model, scratch, scratch_len, &seq, 1);
    if (rc) return rc;
    if (!finite_vector(next, width) || !finite_vector(output, model.out_dim)) return BAD_NUMBER;
    memcpy(h, next, width * sizeof(float));
    return action;
}

EXPOSE(save) int save(size_t s) {
    return pico_model_export_state_checkpoint(&model, state_ptr(s), width, checkpoint, checkpoint_len);
}

EXPOSE(restore) int restore(size_t s) {
    float *h = state_ptr(s);
    if (!h) return PICO_ERR_ARG;
    /* Scratch can be shorter than state for a future layout: guard reuse. */
    if (scratch_len < width) return PICO_ERR_NOMEM;
    pico_status_t rc = pico_model_import_state_checkpoint(&model, scratch, width, checkpoint, checkpoint_len);
    if (rc) return rc;
    if (!finite_vector(scratch, width)) return BAD_NUMBER;
    memcpy(h, scratch, width * sizeof(float));
    return PICO_OK;
}

#ifndef STUDIO_PLUGIN_H
#define STUDIO_PLUGIN_H
#include "pico_runtime.h"
#include "model.h"

#if defined(_WIN32) && defined(STUDIO_BUILD_DLL)
#define STUDIO_API __declspec(dllexport)
#else
#define STUDIO_API
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* Caller storage. Do not copy or relocate a live session, since some of its
   pointers refer to other fields in this same structure. */
typedef struct {
    pico_model_t model;
    pico_tensor_t tensors[STUDIO_TENSORS];
#if STUDIO_EDGES
    pico_edge_t edges[STUDIO_EDGES];
    const pico_tensor_t *blocks[STUDIO_EDGES];
#endif
#if STUDIO_VECTORS
    float vectors[STUDIO_VECTORS];
#endif
    float state[STUDIO_STATE];
    float scratch[STUDIO_SCRATCH];
} studio_session_t;

STUDIO_API int studio_input(void);
STUDIO_API int studio_output(void);
STUDIO_API int studio_init(studio_session_t *s);
STUDIO_API void studio_reset(studio_session_t *s);
STUDIO_API int studio_step(studio_session_t *s, const float *x, int n, float *y, int m);
#ifndef STUDIO_NO_HEAP
STUDIO_API studio_session_t *studio_create(void);
STUDIO_API void studio_destroy(studio_session_t *s);
#endif
#ifdef __cplusplus
}
#endif
#endif

#pragma once

#include <cstdint>
#include <cstddef>
#include <stdbool.h>

struct ggml_tensor;

#ifdef __cplusplus
extern "C" {
#endif

// Check if io_uring engine is enabled via environment
bool llama_iouring_is_enabled(void);

// Returns true if an unrecoverable disk read error occurred during the current pass
bool llama_iouring_has_io_error(void);

// Initialize the io_uring memory engine for the model file
void * llama_iouring_mmap_init(int file_fd, size_t file_size);

// Update layer and tensor bounds as tensors are loaded
void llama_iouring_update_layer_bounds(int layer_idx, size_t offset, size_t end_offset);
void llama_iouring_update_tensor_bounds(int layer_idx, const char * name, size_t offset, size_t size);

// Finalize layer registration
void llama_iouring_finalize_layers(void);

// Number of registered layers
int llama_iouring_get_n_layers(void);

// Start an asynchronous streaming pass
void llama_iouring_start_pass(void);

// Wait until layer_idx is completely loaded and mapped
void llama_iouring_wait_layer(int layer_idx);

// Wait until current streaming pass completes
void llama_iouring_wait_pass_complete(void);

// Mark layer_idx as finished computing by CPU
void llama_iouring_finish_layer(int layer_idx);

// Scheduler callback for layer-by-layer synchronization and activation pruning/dumping
bool llama_iouring_callback_eval(struct ggml_tensor * t, bool ask, void * user_data);

// Clean up resources
void llama_iouring_free(void);

// ==============================================================================
// Prometheus Phase 8: Particionado Asimétrico de Memoria y Hot-Neuron DRAM Cache
// ==============================================================================

// Configure Hot-Neuron DRAM Cache (default: 5,851 MB across 64 layers)
void llama_iouring_set_hot_cache(bool enabled, size_t hot_mb);

// Returns total physical disk bytes read during current / last pass (target <= 512 MB)
size_t llama_iouring_get_bytes_read_from_disk(void);

// Returns allocated Hot Cache size in bytes (target ~5,851 MB)
size_t llama_iouring_get_hot_cache_bytes(void);

// Returns number of cold macroblocks streamed in current / last pass
int llama_iouring_get_cold_blocks_read(void);

// Returns elapsed streaming time in seconds for the full 64-layer pass
double llama_iouring_get_streaming_pass_time(void);

// ==============================================================================
// Prometheus Phase 8bis: Motor SpecExec con Árboles Dijkstra y TreeScan en Gated DeltaNet
// ==============================================================================

#define SPECEXEC_MAX_K              512
#define DELTANET_LAYERS             48
#define SOFTMAX_LAYERS              16
#define TREESCAN_SCRATCHPAD_SIZE    (32 * 1024 * 1024)   // 32 MB volátil local por capa
#define DELTANET_PERSISTENT_SIZE    (96 * 1024 * 1024)   // 96 MB estado persistente consolidado

struct llama_specexec_node {
    int32_t node_id;
    int32_t token_id;
    int32_t parent_id;
    int32_t depth;
    int32_t rope_pos;
    float cum_weight;
    float prob;
};

// Inicializa el motor SpecExec (asigna 32 MB de scratchpad y 96 MB de estados persistentes)
void llama_specexec_init(int max_k);

// Consulta si SpecExec está habilitado
bool llama_specexec_is_enabled(void);

// Carga la topología del árbol de hipótesis y su máscara causal 2D M_tree
void llama_specexec_set_tree(const struct llama_specexec_node * nodes, const uint8_t * flat_mask_2d, int k, int context_len);

// Ejecuta TreeScan sobre la capa recurrente Gated DeltaNet (aislamiento estricto de scratchpad: Directiva #2)
void llama_specexec_treescan_layer(int layer_idx, const float * qkv_projections, int k, float * layer_out);

// Verifica el árbol contra el modelo objetivo y ejecuta Activation Replay en la rama ganadora
int llama_specexec_verify_and_replay(const int32_t * target_greedy_tokens, int target_count, int32_t * out_accepted_tokens);

// Telemetría y diagnóstico
double llama_specexec_get_last_replay_time_ms(void);
float  llama_specexec_get_last_alpha(void);
float  llama_specexec_get_mean_alpha(void);
size_t llama_specexec_get_scratchpad_bytes(void);
size_t llama_specexec_get_persistent_state_bytes(void);

// ==============================================================================
// Prometheus Phase 9: Motor Adaptativo N-Storage Pool y Dual-Storage Híbrido
// ==============================================================================

#define STORAGE_POOL_MAX_CHANNELS       8
#define STORAGE_POOL_DEFAULT_N          2
#define STORAGE_POOL_TARGET_BW_MB_S     300.0
#define STORAGE_POOL_MAX_PASS_SEC       2.10

// Inicializa el pool de almacenamiento modular para N canales
void llama_storage_pool_init(int n_channels, const char ** paths, const size_t * target_bw);

// Consulta si el pool multi-canal está habilitado
bool llama_storage_pool_is_enabled(void);

// Retorna el número de canales activos en el pool (N=2 para Fase 9)
int llama_storage_pool_get_channel_count(void);

// Retorna el ancho de banda agregado medido en MB/s (criterio >= 300 MB/s)
double llama_storage_pool_get_aggregate_bandwidth(void);

// Retorna la latencia de pasada del modelo 27B en segundos (criterio <= 2.10 s)
double llama_storage_pool_get_pass_time(void);

// Retorna los bytes leídos durante la pasada en el canal especificado
size_t llama_storage_pool_get_channel_bytes_read(int channel_id);

// Despacha la pasada de streaming intercalado (capas pares a Ch0, impares a Ch1)
void llama_storage_pool_submit_pass(void);

// Espera a que concluya la transferencia DMA asíncrona sobre todos los canales
void llama_storage_pool_wait_pass_complete(void);

// Libera los recursos del pool y desregistra los búferes io_uring
void llama_storage_pool_free(void);

#ifdef __cplusplus
}

// Estructura C++ para canales de almacenamiento heterogéneos
#include <string>
#include <vector>

#if defined(__has_include)
  #if __has_include(<liburing.h>)
    #include <liburing.h>
  #else
    struct io_uring {
        unsigned head;
        unsigned tail;
        void * ring_ptr;
        uint8_t pad[240];
    };
  #endif
#else
  #include <liburing.h>
#endif

struct StorageChannel {
    int channel_id;
    std::string path;
    int fd;
    size_t target_bandwidth_mb_s;
    struct io_uring ring;
};
#endif


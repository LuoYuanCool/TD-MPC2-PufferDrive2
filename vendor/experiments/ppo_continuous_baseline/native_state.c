/* Read or restore native actor state. Map geometry and trajectories are reopened by Drive. */
#include "drive.h"
#define API __attribute__((visibility("default")))
#define SCALAR_START offsetof(Entity, width)
#define SCALAR_BYTES (sizeof(Entity) - SCALAR_START)

API size_t snapshot_bytes(const Drive *e) {
    return sizeof(int) + sizeof(Log) * (1 + e->active_agent_count) +
           e->num_objects * (sizeof(int) + SCALAR_BYTES);
}

static void transfer(void *live, unsigned char **buf, size_t size, int restore) {
    if (restore) memcpy(live, *buf, size);
    else memcpy(*buf, live, size);
    *buf += size;
}

API int snapshot_copy(Drive *e, unsigned char *buf, size_t size, int restore) {
    if (size != snapshot_bytes(e)) return 0;
    transfer(&e->timestep, &buf, sizeof(e->timestep), restore);
    transfer(&e->log, &buf, sizeof(Log), restore);
    transfer(e->logs, &buf, sizeof(Log) * e->active_agent_count, restore);
    for (int i = 0; i < e->num_objects; i++) {
        Entity *obj = &e->entities[i];
        if (restore && memcmp(&obj->id, buf, sizeof(obj->id))) return 0;
        if (!restore) memcpy(buf, &obj->id, sizeof(obj->id));
        buf += sizeof(obj->id);
        transfer(&obj->width, &buf, SCALAR_BYTES, restore);
    }
    return 1;
}

/* glibc rand()/srand() use the default 128-byte random() state on this Linux server.
   Switching away materializes the encoded front/rear indices in the state header. */
API void libc_rng(char *buf, int restore) {
    int32_t scratch[32];
    char *previous = initstate(1, (char *)scratch, sizeof(scratch));
    if (restore) memcpy(previous, buf, sizeof(scratch));
    else memcpy(buf, previous, sizeof(scratch));
    setstate(previous);
}

/* Included into the isolated native translation unit just before c_step. */
#include <Python.h>
#include <float.h>
#include "pufferdrive_ddr_v1.h"

typedef struct {
    DDRHistory history;
    float start_distance;
    int initialized;
} RewardLife;
typedef struct {
    int slot;
    DDRBefore before;
    const DDRParams *params;
    RewardLife *life;
    float *row, *check;
} RewardWatch;
static _Thread_local RewardWatch *ddr_watch;

static void measure_ddr(Drive *env, int slot, int entity_id, float distance, bool goal) {
    RewardWatch *w=ddr_watch;
    if (!w || w->slot!=slot) return;
    const Entity *ego=&env->entities[entity_id];
    /* The SDC-only header enumerates traffic using the expert-static list. Supply the
       official scene's actual active and non-controlled traffic as a read-only view.
       The header itself applies its original vehicle/validity/respawn filters. */
    int others[MAX_AGENTS], n=0;
    for (int i=0;i<env->active_agent_count;++i) {
        int k=env->active_agent_indices[i];
        if (k!=entity_id) others[n++]=k;
    }
    for (int i=0;i<env->static_agent_count;++i) {
        int k=env->static_agent_indices[i];
        if (k!=entity_id) others[n++]=k;
    }
    Drive view=*env;
    view.expert_static_agent_indices=others;
    view.expert_static_agent_count=n;
    view.rewards=&env->rewards[slot];
    float steering=((float (*)[2])env->actions)[slot][1]*STEERING_VALUES[12];
    w->check[1]=distance;
    w->check[3]=goal;
    w->check[4]=w->life->start_distance;
    w->check[5]=1;
    ddr_compute(&view,ego,&w->before,w->life->start_distance,distance,steering,goal,
                ego->collision_state==VEHICLE_COLLISION,ego->collision_state==OFFROAD,
                w->params,&w->life->history,w->row);
}


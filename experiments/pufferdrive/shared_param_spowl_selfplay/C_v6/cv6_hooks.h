/* Compiled only into the C_v6 observer. No writes to native vehicle state. */
#include <Python.h>
#include <float.h>
#include "pufferdrive_ddr_v1.h"

enum { V3=0, GLOBAL=1, DEADLINE=2 };

static float cv6_initial(float d0, float goal_radius, float T0, float v0) {
    return clip(fmaxf(1.4f*fmaxf(0.f,d0-goal_radius)/T0, v0), 10.f, 30.f);
}

static float cv6_free(int route, float base, float d, float radius, float left) {
    if (route==V3) return 10.f;
    if (route==GLOBAL) return 30.f;
    float need=1.4f*fmaxf(0.f,d-radius)/fmaxf(.5f,left);
    return clip(fmaxf(base,need),10.f,30.f);
}

typedef struct {
    DDRHistory history;
    float start_distance;
    int initialized;
    float v0, v_base;
} RewardLife;

typedef struct {
    int cap;
    const unsigned char *slot_mask;
    const DDRBefore *befores;
    const DDRParams *params;
    RewardLife *lives;
    float *rows;
    float *checks;
    Entity frame[MAX_AGENTS];
    int frame_count;
} RewardWatchAll;

static _Thread_local RewardWatchAll *ddr_watch_all=NULL;

static void cv6_capture_motion(Drive *env) {
    RewardWatchAll *w=ddr_watch_all;
    if (!w) return;
    int n=0;
    for (int i=0;i<env->active_agent_count;++i)
        w->frame[n++]=env->entities[env->active_agent_indices[i]];
    for (int i=0;i<env->static_agent_count;++i)
        w->frame[n++]=env->entities[env->static_agent_indices[i]];
    w->frame_count=n;
}

/* Read identical physical dynamics and lane / comfort history for optional
   counterfactual rewards. Only the selected route modifies its history. */
static void measure_ddr_all(Drive *env,int slot,int entity_id,float distance,bool goal) {
    RewardWatchAll *w=ddr_watch_all;
    if (!w || slot<0 || slot>=w->cap || !w->slot_mask[slot]) return;
    const Entity *ego=&w->frame[slot];
    const Entity *live=&env->entities[entity_id];
    Drive view=*env;
    view.expert_static_agent_count=w->frame_count;
    view.rewards=&env->rewards[slot];
    float steering=((float (*)[2])env->actions)[slot][1]*STEERING_VALUES[12];
    RewardLife *life=&w->lives[slot];
    float *row=w->rows+slot*DDR_COUNT;
    float *check=w->checks+slot*6;
    check[1]=distance;
    check[3]=goal;
    check[4]=life->start_distance;
    check[5]=1.f;
    const DDRBefore *prev=&w->befores[slot];
    /* c_step increments timestep before motion, so the just-taken action
       began with episode_length - timestep ticks left. */
    float left=(env->episode_length-env->timestep)*env->dt;
    int actual=w->params->route;
    int from=w->params->rescore?V3:actual;
    int to=w->params->rescore?DEADLINE:actual;
    const DDRHistory in=life->history;
    for (int route=from;route<=to;route++) {
        DDRHistory h=in;
        DDRParams p=*w->params;
        p.route=route;
        p.free_speed_mps=cv6_free(route,life->v_base,prev->distance,env->goal_radius,left);
        float temp[DDR_COUNT]={0};
        float *v=(actual==route ? row:temp);
        ddr_compute(&view,ego,prev,life->start_distance,distance,steering,goal,
                    live->collision_state==VEHICLE_COLLISION,live->collision_state==OFFROAD,
                    &p,&h,v,w->frame,slot);
        if (actual==route) life->history=h;
        /* For scoring on identical transitions only drive and overspeed
           depend on the route. Positive progress and flow depend on the cap. */
        row[DDR_drive_v3+route]=v[DDR_drive_reward];
        row[DDR_speed_v3+route]=v[DDR_speed_reward];
        row[DDR_progress_v3+route]=v[DDR_progress];
    }
    row[DDR_v0]=life->v0;
    row[DDR_v_base]=life->v_base;
}

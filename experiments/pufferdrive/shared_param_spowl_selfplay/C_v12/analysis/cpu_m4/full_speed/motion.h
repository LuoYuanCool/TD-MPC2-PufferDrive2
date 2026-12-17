/* Private C_v12 Classic observer. Include after cv6_hooks.h, before c_step.
 * Call m4_motion_pre(env) on entry, m4_motion_end(env) immediately before
 * record_all_agents(env). The native scene, rewards and DDR history are read only.
 * First-life selection is done by the caller in Python.
 *
 * mon[s][120:148] columns, also used for the independent scan
 *  0 pre_event     1 unsafe_before  2 unsafe_after   3 reached
 *  4 ddr_goal      5 clean_nominal  6 native_reward  7 obs_incident
 *  8 eligible      9 length        10 acceleration  11 steering
 * 12 beta         13 yaw_delta     14 v0            15 v_raw
 * 16 v_clipped    17 v_old_heading 18 v_new_heading 19 dot_old
 * 20 dot_new      21 cos_gap       22 ddr_accel     23 zero_cross
 * 24 heading_flip 25 clipped       26 heading0      27 heading1
 *
 * v0 and v_new_heading follow Classic/observations (sqrtf). v_old_heading
 * follows the DDR convention (hypotf, sign from the pre-action heading).
 * Both post-motion values use the physical snapshot taken before stopping
 * on arrival. A switch induced by the heading can occur without braking.
 */
#ifndef M4_MOTION_H
#define M4_MOTION_H

static inline int m4_opposite(float a, float b) {
    return (a < 0.f && b > 0.f) || (a > 0.f && b < 0.f);
}

static inline void m4_prepare(const Drive *env, const Entity *a, int s, float *r) {
    for (int i=8; i<28; ++i) r[i]=NAN;
    r[8]=(env->dynamics_model==CLASSIC && env->action_type==1 &&
          !a->stopped && !a->removed && a->respawn_timestep==-1 &&
          a->length>0.f && isfinite(a->length) && a->x!=INVALID_POSITION);
    if (!r[8]) return;
    r[9]=a->length;
    r[10]=env->actions[2*s]*ACCELERATION_VALUES[6];
    r[11]=env->actions[2*s+1]*STEERING_VALUES[12];
    r[12]=tanh(.5*tanf(r[11]));
    float proj=a->vx*a->heading_x + a->vy*a->heading_y;
    r[14]=copysignf(sqrtf(a->vx*a->vx + a->vy*a->vy),proj);
    r[15]=r[14]+r[10]*env->dt;
    r[16]=clipSpeed(r[15]);
    r[23]=m4_opposite(r[14],r[16]);
    r[25]=(r[15]!=r[16]);
    r[26]=a->heading;
}

static inline void m4_finish(const Entity *post, float hx, float hy, float *r) {
    if (!r[8]) return;
    r[27]=post->heading;
    r[13]=r[27]-r[26];
    r[19]=post->vx*hx + post->vy*hy;
    r[20]=post->vx*post->heading_x + post->vy*post->heading_y;
    r[17]=copysignf(hypotf(post->vx,post->vy),r[19]);
    r[18]=copysignf(sqrtf(post->vx*post->vx + post->vy*post->vy),r[20]);
    r[21]=cosf(r[12]-r[13]);
    r[24]=m4_opposite(r[16],r[18]);
}

static void m4_motion_pre(Drive *env) {
    const RewardWatchAll *w=ddr_watch_all;
    if (!mon || !w || !watch_all) return;
    for (int s=0; s<env->active_agent_count && s<w->cap; ++s) {
        if (!w->slot_mask[s]) continue;
        const Entity *a=&env->entities[env->active_agent_indices[s]];
        float *r=mon[s]+120;
        r[0]=a->collision_state;  /* at tick zero this is c_reset's result */
        r[1]=w->lives[s].history.unsafe;
        r[7]=env->observations[(size_t)s*watch_all->width+5];
        m4_prepare(env,a,s,r);
    }
}

static void m4_motion_end(Drive *env) {
    const RewardWatchAll *w=ddr_watch_all;
    if (!mon || !w || !watch_all) return;
    for (int s=0; s<env->active_agent_count && s<w->cap; ++s) {
        if (!w->slot_mask[s]) continue;
        const DDRBefore *b=&w->befores[s];
        const RewardLife *life=&w->lives[s];
        const float *row=w->rows+s*DDR_COUNT;
        float *r=mon[s]+120;
        r[2]=life->history.unsafe;
        r[3]=w->checks[6*s+3];
        r[4]=row[DDR_goal_reward];
        r[5]=r[3] ? w->params->goal_weight *
            clip((life->start_distance-env->goal_radius)/w->params->goal_ramp_m,0,1) : 0.f;
        r[6]=env->rewards[s];  /* simulator reward, distinct from training DDR */
        r[22]=row[DDR_accel_mps2];
        m4_finish(&w->frame[s],b->heading_x,b->heading_y,r);
    }
}

/* Private single-step physics scan, independent of all observed scenes.
 * x[n,5] contains signed speed, positive length, normalized longitudinal
 * and steering actions, and heading (radians). Each row runs the unmodified
 * move_dynamics on a new local vehicle. No DDR or event path is executed.
 * out[n,28] has columns 0..7 and 22 set to NaN. Invalid input rows are
 * flagged by eligible=0. All buffers must be contiguous float32. */
__attribute__((visibility("default")))
void m4_motion_scan(int n, const float *x, float *out) {
    for (int i=0; i<n; ++i) {
        const float *p=x+(size_t)i*5;
        float *r=out+(size_t)i*28;
        for (int j=0; j<28; ++j) r[j]=NAN;
        r[8]=0.f;
        if (!(isfinite(p[0]) && isfinite(p[1]) && p[1]>0.f &&
              fabsf(p[2])<=1.f && fabsf(p[3])<=1.f && isfinite(p[4]))) continue;
        float action[]={p[2],p[3]};
        float hx=cosf(p[4]), hy=sinf(p[4]);
        Entity ego={.type=VEHICLE,.length=p[1],.heading=p[4],.heading_x=hx,.heading_y=hy,
                    .vx=p[0]*hx,.vy=p[0]*hy,.respawn_timestep=-1,.valid=1};
        Drive scene={.entities=&ego,.actions=action,.dt=.1f,.dynamics_model=CLASSIC,.action_type=1};
        m4_prepare(&scene,&ego,0,r);
        move_dynamics(&scene,0,0);
        m4_finish(&ego,hx,hy,r);
    }
}
#endif

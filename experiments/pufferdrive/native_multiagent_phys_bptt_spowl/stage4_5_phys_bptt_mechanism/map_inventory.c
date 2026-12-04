/* Static map metadata only. Reuse the actual native target selection and initialization. */
#include "native_batch.c"

typedef struct {
    char id[17];
    int track, count;
    float distance, x, y, vx, vy, heading, gx, gy;
    float path_x[91], path_y[91];
    int valid[91];
} InventoryRow;

API int inspect_map(const char *path, InventoryRow *result) {
    Drive d = {.num_agents=MAX_AGENTS, .max_controlled_agents=MAX_AGENTS,
               .control_mode=CONTROL_AGENTS, .init_mode=INIT_ALL_VALID, .init_steps=0};
    d.entities=load_map_binary(path,&d);
    if (!d.entities) return -1;
    memcpy(result->id,d.scenario_id,16);
    result->id[16]=0;
    InventoryRow *world=calloc(d.num_objects,sizeof(*world));
    if (!world) abort();
    for (int i=0;i<d.num_objects;i++) {
        Entity *e=d.entities+i;
        InventoryRow *w=world+i;
        if (!e->traj_valid || e->array_size!=91) continue;
        w->count=e->array_size;
        w->x=e->traj_x[0]; w->y=e->traj_y[0]; w->vx=e->traj_vx[0]; w->vy=e->traj_vy[0];
        w->heading=e->traj_heading[0]; w->gx=e->goal_position_x; w->gy=e->goal_position_y;
        memcpy(w->path_x,e->traj_x,sizeof(w->path_x)); memcpy(w->path_y,e->traj_y,sizeof(w->path_y));
        memcpy(w->valid,e->traj_valid,sizeof(w->valid));
    }
    set_means(&d);
    set_active_agents(&d);
    set_start_position(&d);
    Layout layout={0};
    int status=target_layout(&d,&layout);
    if (status) {
        InventoryRow *w=world+layout.entity_index;
        memcpy(w->id,result->id,sizeof(w->id));
        *result=*w; result->track=layout.track_id; result->distance=layout.initial_distance;
        if (w->count!=91) status=-2;
    }
    for (int i=0;i<d.num_entities;i++) free_entity(d.entities+i);
    free(d.entities); free(d.active_agent_indices); free(d.static_agent_indices);
    free(d.expert_static_agent_indices); free(d.tracks_to_predict_indices); free(world);
    return status;
}


// SDC and one eligible vehicle exhaust the two control slots.
// The short-trip object 103 never qualifies, independent of list order.
static void check_order(int near_first) {
    int ok[] = {1,1,1};
    float zero[3] = {0}, normal[] = {25,25,25}, near[] = {8,8.5,9}, v[] = {5,5,5};
    Entity e[3] = {0};
    for (int i=0; i<3; i++) {
        e[i] = (Entity){.type=VEHICLE, .array_size=3, .id=101, .traj_valid=ok, .traj_x=zero,
            .traj_y=zero, .traj_z=zero, .traj_vx=zero, .traj_vy=zero, .traj_vz=zero, 
            .traj_heading=zero, .width=2, .length=4, .goal_position_x=80};
    }
    int n = near_first ? 1 : 2, c = 3-n;
    e[c].id = 102; e[c].traj_x = normal;
    e[n].id = 103; e[n].traj_x = near; e[n].traj_vx = v; e[n].goal_position_x=9;
    float obs[2*1121] = {0}; Log logs[2] = {0}; GridMap grid = {0};
    Drive d = {.entities=e, .num_objects=3, .num_entities=3, .num_agents=2, .sdc_track_index=0,
        .control_mode=CONTROL_VEHICLES, .init_mode=INIT_ALL_VALID, .dt=.1, .observations=obs,
        .logs=logs, .grid_map=&grid};
    set_active_agents(&d);
    assert(d.active_agent_count==2 && d.active_agent_indices[0]==0 && d.active_agent_indices[1]==c);
    assert(d.static_agent_count==1 && d.static_agent_indices[0]==n);
    int replay = REV==2 || !near_first;
    assert(d.expert_static_agent_count==replay && (!replay || d.expert_static_agent_indices[0]==n));
    c_reset(&d);
    advance(&d);
    assert(e[n].valid && e[n].x==(replay ? 8.5f : 8.0f));
    assert(e[n].vx==((replay && REV>0)? 5.0f : 0.0f));
    printf("rev=%d near=%s controlled=101,102 id=103 replay=%d x1=%.1f vx1=%.1f\n",
        REV, near_first?"first":"last",replay,e[n].x,e[n].vx);
    free(d.active_agent_indices);
    free(d.static_agent_indices);
    free(d.expert_static_agent_indices);
}

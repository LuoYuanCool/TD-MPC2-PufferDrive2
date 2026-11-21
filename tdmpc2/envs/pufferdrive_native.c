#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <sys/wait.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include "drive.h"
#include <float.h>
#include "pufferdrive_ddr_v1.h"

#define OBS_SIZE (EGO_FEATURES_CLASSIC + PARTNER_FEATURES * (MAX_AGENTS - 1) + \
                  ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS)
#define CAPSULE "pufferdrive.sdc"
#define ADAPTER_VERSION "womd-sdc-replay-v2"

typedef struct {
    Drive drive;
    double speed_sum;
    double reward_sum;
    double goal_reward;
    double collision_reward;
    double offroad_reward;
    float start_distance;
    int steps;
    bool done, use_ddr;
    DDRParams ddr_params;
    DDRHistory ddr_history;
} Scenario;

static void close_scenario(Scenario *scenario) {
    free_allocated(&scenario->drive);
    free(scenario->drive.map_name);
    free(scenario);
}

static void destroy(PyObject *capsule) {
    close_scenario(PyCapsule_GetPointer(capsule, CAPSULE));
}

static Entity *ego(Scenario *scenario) {
    Drive *drive = &scenario->drive;
    return &drive->entities[drive->active_agent_indices[0]];
}

static float goal_distance(Scenario *scenario) {
    Entity *agent = ego(scenario);
    return hypotf(agent->x - agent->goal_position_x, agent->y - agent->goal_position_y);
}

static int configure_traffic(Drive *env) {
    if (env->active_agent_count != 1 || env->active_agent_indices[0] != env->sdc_track_index ||
        env->entities[env->sdc_track_index].type != VEHICLE ||
        !env->entities[env->sdc_track_index].traj_valid[env->init_steps]) {
        PyErr_SetString(PyExc_ValueError, "Expected one valid SDC vehicle at the initial WOMD frame");
        return -1;
    }

    // The observation has 31 neighbor rows. Replay and collision checks can
    // still track every actor with a valid frame in this scenario.
    int *background = malloc(env->num_objects * sizeof(int));
    int *experts = malloc(env->num_objects * sizeof(int));
    if (!background || !experts) {
        free(background);
        free(experts);
        PyErr_NoMemory();
        return -1;
    }

    int count = 0;
    for (int i = 0; i < env->num_objects; ++i) {
        if (i == env->sdc_track_index)
            continue;
        Entity *actor = &env->entities[i];
        actor->active_agent = 0;
        if (actor->type < VEHICLE || actor->type > CYCLIST)
            continue;
        for (int t = env->init_steps; t < env->episode_length && t < actor->array_size; ++t) {
            if (actor->traj_valid[t]) {
                actor->mark_as_expert = 1;
                background[count] = experts[count] = i;
                ++count;
                break;
            }
        }
    }
    free(env->static_agent_indices);
    free(env->expert_static_agent_indices);
    env->static_agent_indices = background;
    env->expert_static_agent_indices = experts;
    env->static_agent_count = env->expert_static_agent_count = count;
    env->num_actors = env->active_agent_count + count;
    return 0;
}

static PyObject *open_scenario(PyObject *self, PyObject *args) {
    const char *path;
    PyObject *params = NULL;
    if (!PyArg_ParseTuple(args, "s|O!", &path, &PyDict_Type, &params))
        return NULL;
    FILE *file = fopen(path, "rb");
    if (!file)
        return PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
    int sdc, predicted, objects;
    bool header_ok = fseek(file, 16, SEEK_SET) == 0 && fread(&sdc, sizeof(int), 1, file) == 1 &&
        fread(&predicted, sizeof(int), 1, file) == 1 && predicted >= 0 &&
        fseek(file, (long)predicted * sizeof(int), SEEK_CUR) == 0 && fread(&objects, sizeof(int), 1, file) == 1;
    fclose(file);
    if (!header_ok || sdc < 0 || sdc >= objects) {
        PyErr_Format(PyExc_ValueError, "WOMD scene has an invalid SDC index: %s", path);
        return NULL;
    }

    Scenario *scenario = calloc(1, sizeof(Scenario));
    if (!scenario)
        return PyErr_NoMemory();
    if (params && ddr_read_params(params, &scenario->ddr_params) != 0) {
        free(scenario);
        return NULL;
    }
    scenario->use_ddr = params != NULL;
    Drive *env = &scenario->drive;
    *env = (Drive){.map_name = strdup(path), .action_type = 1, .dynamics_model = CLASSIC,
                   .control_mode = CONTROL_SDC_ONLY, .init_mode = INIT_ALL_VALID,
                   .num_agents = 1, .episode_length = TRAJECTORY_LENGTH, .dt = 0.1f,
                   .goal_behavior = GOAL_STOP, .goal_radius = 2.0f, .goal_speed = 100.0f,
                   .reward_goal = 1.0f, .reward_goal_post_respawn = 0.25f,
                   .reward_vehicle_collision = -0.5f, .reward_offroad_collision = -0.5f,
                   .render_mode = RENDER_HEADLESS};
    if (!env->map_name) {
        free(scenario);
        return PyErr_NoMemory();
    }
    allocate(env);
    if (configure_traffic(env) != 0) {
        close_scenario(scenario);
        return NULL;
    }
    c_reset(env);
    scenario->start_distance = goal_distance(scenario);
    scenario->ddr_history.previous_lane = -1;
    scenario->ddr_history.unsafe = ego(scenario)->collision_state != 0;
    PyObject *capsule = PyCapsule_New(scenario, CAPSULE, destroy);
    if (!capsule)
        close_scenario(scenario);
    return capsule;
}

static PyObject *observation(PyObject *self, PyObject *capsule) {
    Scenario *scenario = PyCapsule_GetPointer(capsule, CAPSULE);
    if (!scenario)
        return NULL;
    npy_intp size = OBS_SIZE;
    PyObject *result = PyArray_SimpleNew(1, &size, NPY_FLOAT32);
    if (result)
        memcpy(PyArray_DATA((PyArrayObject *)result), scenario->drive.observations, OBS_SIZE * sizeof(float));
    return result;
}

static PyObject *step_many(PyObject *self, PyObject *args) {
    PyObject *handles;
    PyArrayObject *selected, *events = NULL, *components = NULL;
    PyArrayObject *actions, *obs, *rewards, *terminals, *truncations;
    int active, workers;
    if (!PyArg_ParseTuple(args, "O!O!O!O!O!O!iiO!|O!O!", &PyList_Type, &handles,
                          &PyArray_Type, &actions, &PyArray_Type, &obs, &PyArray_Type, &rewards,
                          &PyArray_Type, &terminals, &PyArray_Type, &truncations, &active, &workers,
                          &PyArray_Type, &selected, &PyArray_Type, &events, &PyArray_Type, &components))
        return NULL;
    if (active < 1 || active > PyList_Size(handles) || workers < 1 ||
        PyArray_TYPE(actions) != NPY_FLOAT32 || PyArray_TYPE(obs) != NPY_FLOAT32 ||
        PyArray_TYPE(rewards) != NPY_FLOAT32 || PyArray_TYPE(terminals) != NPY_BOOL ||
        PyArray_TYPE(truncations) != NPY_BOOL || PyArray_TYPE(selected) != NPY_BOOL ||
        !PyArray_ISCARRAY_RO(actions) || !PyArray_ISCARRAY(obs) || !PyArray_ISCARRAY_RO(selected) ||
        !PyArray_ISCARRAY(rewards) || !PyArray_ISCARRAY(terminals) || !PyArray_ISCARRAY(truncations) ||
        PyArray_NDIM(actions) != 2 || PyArray_DIM(actions, 1) != 2 || PyArray_DIM(actions, 0) < active ||
        PyArray_NDIM(obs) != 2 || PyArray_DIM(obs, 1) != OBS_SIZE || PyArray_DIM(obs, 0) < active ||
        PyArray_SIZE(rewards) < active || PyArray_SIZE(terminals) < active || PyArray_SIZE(truncations) < active ||
        PyArray_NDIM(selected) != 1 || PyArray_SIZE(selected) < active ||
        (components && (PyArray_TYPE(components) != NPY_FLOAT32 || !PyArray_ISCARRAY(components) ||
                        PyArray_NDIM(components) != 2 || PyArray_DIM(components, 0) < active ||
                        PyArray_DIM(components, 1) != DDR_COUNT)) ||
        (events && (PyArray_TYPE(events) != NPY_UINT8 || !PyArray_ISCARRAY(events) ||
                    PyArray_NDIM(events) != 1 || PyArray_SIZE(events) < active))) {
        PyErr_SetString(PyExc_ValueError, "Invalid PufferDrive batch buffers");
        return NULL;
    }
    Scenario *scenarios[active];
    const npy_bool *enabled = PyArray_DATA(selected);
    const float *act = PyArray_DATA(actions);
    for (int i = 0; i < active; ++i) {
        if (!enabled[i])
            continue;
        scenarios[i] = PyCapsule_GetPointer(PyList_GET_ITEM(handles, i), CAPSULE);
        if (!scenarios[i])
            return NULL;
        if (scenarios[i]->use_ddr != (components != NULL)) {
            PyErr_SetString(PyExc_ValueError, "DDR-v1 step buffers must match the scenario reward mode");
            return NULL;
        }
        if (scenarios[i]->done) {
            PyErr_Format(PyExc_RuntimeError, "Reset completed SDC scenario in slot %d before stepping", i);
            return NULL;
        }
        if (!isfinite(act[i * 2]) || !isfinite(act[i * 2 + 1]) ||
            fabsf(act[i * 2]) > 1.0f || fabsf(act[i * 2 + 1]) > 1.0f) {
            PyErr_Format(PyExc_ValueError, "SDC actions must be finite and normalized in slot %d", i);
            return NULL;
        }
    }
    float *observations = PyArray_DATA(obs), *rew = PyArray_DATA(rewards);
    npy_bool *term = PyArray_DATA(terminals), *trunc = PyArray_DATA(truncations);
    npy_uint8 *event = events ? PyArray_DATA(events) : NULL;
    float *ddr_rows = components ? PyArray_DATA(components) : NULL;
    Py_BEGIN_ALLOW_THREADS
    #pragma omp parallel for num_threads(workers) if(active > 1)
    for (int i = 0; i < active; ++i) {
        if (!enabled[i]) {
            if (ddr_rows) memset(ddr_rows + i * DDR_COUNT, 0, DDR_COUNT * sizeof(float));
            rew[i] = 0;
            term[i] = trunc[i] = false;
            if (event)
                event[i] = 0;
            continue;
        }
        Scenario *scenario = scenarios[i];
        Drive *env = &scenario->drive;
        Entity *sdc = ego(scenario);
        DDRBefore before = {0};
        if (ddr_rows) {
            float signed_speed = copysignf(hypotf(sdc->vx, sdc->vy), sdc->vx*sdc->heading_x+sdc->vy*sdc->heading_y);
            before = (DDRBefore){goal_distance(scenario), sdc->x, sdc->y, signed_speed, sdc->heading_x, sdc->heading_y};
        }
        memcpy(env->actions, &act[i * 2], 2 * sizeof(float));
        c_step(env);
        bool reached = sdc->current_goal_reached;
        bool time_limit = env->truncations[0];
        if (reached && !time_limit)
            add_log(env);
        scenario->done = reached || time_limit;
        term[i] = reached;
        trunc[i] = time_limit && !reached;
        rew[i] = env->rewards[0];
        if (event)
            event[i] = sdc->collision_state == VEHICLE_COLLISION ? 1 : sdc->collision_state == OFFROAD ? 2 : 0;
        memcpy(&observations[i * OBS_SIZE], env->observations, OBS_SIZE * sizeof(float));
        scenario->speed_sum += hypotf(sdc->vx, sdc->vy);
        scenario->reward_sum += rew[i];
        if (reached)
            scenario->goal_reward += env->reward_goal;
        else if (sdc->collision_state == VEHICLE_COLLISION)
            scenario->collision_reward += env->reward_vehicle_collision;
        else if (sdc->collision_state == OFFROAD)
            scenario->offroad_reward += env->reward_offroad_collision;
        if (ddr_rows) {
            float *v = ddr_rows + i * DDR_COUNT;
            ddr_compute(env, sdc, &before, scenario->start_distance, goal_distance(scenario),
                        act[i*2+1]*STEERING_VALUES[12], reached, sdc->collision_state == VEHICLE_COLLISION,
                        sdc->collision_state == OFFROAD, &scenario->ddr_params, &scenario->ddr_history, v);
            rew[i] = v[DDR_training_reward];
        }
        ++scenario->steps;
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject *metrics(PyObject *self, PyObject *capsule) {
    Scenario *scenario = PyCapsule_GetPointer(capsule, CAPSULE);
    if (!scenario)
        return NULL;
    Log *log = &scenario->drive.log;
    float completion = log->goals_reached_this_episode > 0 ? 1.0f :
        fminf(1.0f, fmaxf(0.0f, 1.0f - goal_distance(scenario) / fmaxf(scenario->start_distance, 1e-6f)));
    double jerk = scenario->reward_sum - scenario->goal_reward - scenario->collision_reward - scenario->offroad_reward;
    return Py_BuildValue("{s:d,s:d,s:d,s:d,s:d,s:d,s:s#,s:d,s:d,s:d,s:d,s:d,s:d,s:d,s:d}",
                         "success", (double)log->goals_reached_this_episode,
                         "collision_rate", (double)log->collision_rate, "offroad_rate", (double)log->offroad_rate,
                         "dnf_rate", (double)log->dnf_rate,
                         "average_speed", scenario->speed_sum / (scenario->steps ? scenario->steps : 1),
                         "route_completion", (double)completion, "scenario_id", scenario->drive.scenario_id,
                         (Py_ssize_t)strnlen(scenario->drive.scenario_id, 16), "native_episode_return", (double)log->episode_return,
                         "collision_steps", (double)log->collisions_per_agent,
                         "offroad_steps", (double)log->offroad_per_agent,
                         "reward_goal_total", scenario->goal_reward, "reward_collision_total", scenario->collision_reward,
                         "reward_offroad_total", scenario->offroad_reward, "reward_jerk_total", jerk,
                         "start_goal_distance", (double)scenario->start_distance);
}

static PyObject *snapshot(PyObject *self, PyObject *capsule) {
    Scenario *scenario = PyCapsule_GetPointer(capsule, CAPSULE);
    if (!scenario)
        return NULL;
    Drive *env = &scenario->drive;
    PyObject *actors = PyList_New(env->num_actors);
    if (!actors)
        return NULL;
    for (int i = 0; i < env->num_actors; ++i) {
        int index = i == 0 ? env->active_agent_indices[0] : env->expert_static_agent_indices[i - 1];
        Entity *actor = &env->entities[index];
        PyObject *state = Py_BuildValue("{s:i,s:i,s:O,s:(dd),s:(dd),s:d}", "index", index, "id", actor->id,
                                        "valid", actor->valid ? Py_True : Py_False,
                                        "position", (double)actor->x, (double)actor->y,
                                        "velocity", (double)actor->vx, (double)actor->vy,
                                        "heading", (double)actor->heading);
        if (!state) {
            Py_DECREF(actors);
            return NULL;
        }
        PyList_SET_ITEM(actors, i, state);
    }
    return Py_BuildValue("{s:i,s:i,s:(dd),s:N}", "timestep", env->timestep, "sdc_index", env->sdc_track_index,
                         "world_mean", (double)env->world_mean_x, (double)env->world_mean_y, "actors", actors);
}

static PyObject *render(PyObject *self, PyObject *capsule) {
    Scenario *scenario = PyCapsule_GetPointer(capsule, CAPSULE);
    if (!scenario)
        return NULL;
    const char *display = getenv("DISPLAY");
    if (!display || !*display) {
        PyErr_SetString(PyExc_RuntimeError, "Run the PufferDrive renderer with an existing DISPLAY or xvfb-run");
        return NULL;
    }
    c_render(&scenario->drive, VIEW_MODE_SIM_STATE, true);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"open_scenario", open_scenario, METH_VARARGS, NULL},
    {"observation", observation, METH_O, NULL},
    {"step_many", step_many, METH_VARARGS, NULL},
    {"metrics", metrics, METH_O, NULL},
    {"snapshot", snapshot, METH_O, NULL},
    {"render", render, METH_O, NULL},
    {NULL, NULL, 0, NULL},
};

static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_pufferdrive_sdc", NULL, -1, methods};

PyMODINIT_FUNC PyInit__pufferdrive_sdc(void) {
    import_array();
    PyObject *result = PyModule_Create(&module);
    if (result) {
#define DDR_NAME(k) #k,
        const char *names[] = { DDR_COLUMNS(DDR_NAME) };
#undef DDR_NAME
        PyObject *columns = PyTuple_New(DDR_COUNT);
        if (!columns) { Py_DECREF(result); return NULL; }
        for (int i=0; i<DDR_COUNT; ++i) {
            PyObject *name = PyUnicode_FromString(names[i]);
            if (!name) { Py_DECREF(columns); Py_DECREF(result); return NULL; }
            PyTuple_SET_ITEM(columns, i, name);
        }
        PyModule_AddObject(result, "DDR_COLUMNS", columns);
        PyModule_AddIntConstant(result, "OBS_SIZE", OBS_SIZE);
        PyModule_AddIntConstant(result, "MAX_EPISODE_STEPS", TRAJECTORY_LENGTH - 1);
        PyModule_AddIntConstant(result, "EGO_FEATURES", EGO_FEATURES_CLASSIC);
        PyModule_AddIntConstant(result, "PARTNER_FEATURES", PARTNER_FEATURES);
        PyModule_AddIntConstant(result, "PARTNER_ROWS", MAX_AGENTS - 1);
        PyModule_AddIntConstant(result, "ROAD_FEATURES", ROAD_FEATURES);
        PyModule_AddIntConstant(result, "ROAD_ROWS", MAX_ROAD_SEGMENT_OBSERVATIONS);
        PyModule_AddStringConstant(result, "ADAPTER_VERSION", ADAPTER_VERSION);
    }
    return result;
}

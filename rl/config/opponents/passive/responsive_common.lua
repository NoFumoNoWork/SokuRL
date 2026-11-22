-- Defensive God-AI helpers are supplied, byte-for-byte, by passive_opponents.py.
require("function_command.txt")
require("def_clc.lua")
require("god_guard_fragment.lua")

local pending = nil
local failed_escapes = 0
local guard_losses = 0
local old_hp = 10000
local last_guard_loss = -1000
local next_probe = 0
local force_escape = false
local previous_action = -1
local crush_escape_until = -1
local crush_escape_budget = 0

local function corner()
    return (x < 180 and ex > x) or (x > 1100 and ex < x)
end

local function board_escape_axis()
    if x < 180 then return ACT_RIGHT end
    if x > 1100 then return ACT_LEFT end
    return back
end

local function jump_escape_axis()
    return corner() and ACT_UP or u_back
end

local function wake_axis()
    return x < 640 and ACT_RIGHT or ACT_LEFT
end

local function phase(name, reason)
    if style_phase ~= name then
        style_phase = name
        style_phase_at = frame
        style_transitions = style_transitions + 1
    end
    style_reason, style_phase_age = reason, frame - style_phase_at
end

local function mode(name, reason)
    if passive_mode ~= name then
        force_escape = name == "escape"
        passive_mode = name
        passive_mode_switches = passive_mode_switches + 1
        passive_mode_reason = reason
        failed_escapes, guard_losses = 0, 0
    end
end

local function feedback()
    if (my_act == 143 or my_act == 145) and previous_action ~= my_act and my_hp > 4000 then
        mode("escape", "guard_crush_recovery")
        crush_escape_until = frame + 120
        crush_escape_budget = 3
        passive_crush_entries = passive_crush_entries + 1
    end
    previous_action = my_act
    if pending ~= nil and (frame - pending.at >= 28 or my_hp < pending.hp) then
        local room_gain = math.min(x, 1280-x) - pending.room
        local gap_gain = dis - pending.gap
        if my_hp >= pending.hp and (room_gain >= 70 or gap_gain >= 75 or not corner()) then
            failed_escapes = 0
            passive_escape_successes = passive_escape_successes + 1
        else
            failed_escapes = failed_escapes + 1
            passive_escape_failures = passive_escape_failures + 1
        end
        pending = nil
        if failed_escapes >= 2 then mode("guard", "two_failed_escape_attempts") end
    end
    if passive_mode == "guard" and my_hp < old_hp and frame-last_guard_loss >= 24 then
        guard_losses = guard_losses + 1
        passive_guard_failures = passive_guard_failures + 1
        last_guard_loss = frame
        if guard_losses >= 2 then mode("escape", "repeated_guard_damage") end
    end
    old_hp = my_hp
end

local function emit(axis, button, frames, label, reason)
    phase(label, reason)
    for i = 1, frames do
        feedback()
        key_reset()
        if axis ~= nil then key_on(axis) end
        if button ~= nil then key_on(button) end
        yield()
    end
    key_reset()
end

local function guarded(frames, reason)
    if weather == 13 then
        emit(back, nil, frames, "typhoon_retreat", reason)
        return
    end
    for i = 1, frames do
        feedback()
        key_reset()
        if passive_source_guard() then
            phase("source_guard", reason)
            passive_source_guards = passive_source_guards + 1
        else
            key_on(y > 0 and back or passive_rest_low and d_back or back)
            phase("patient_guard", reason)
        end
        yield()
    end
    key_reset()
end

local function mobile()
    return my_hitstop == 0 and (my_act <= 10 or (my_act >= 200 and my_act <= 214)
           or get_fflags(0,16))
end

local function attempt(axis, button, label)
    if pending == nil then
        pending = {at=frame, hp=my_hp, room=math.min(x,1280-x), gap=dis}
        passive_escape_attempts = passive_escape_attempts + 1
    end
    emit(axis, button, 5, label, "bounded_escape_attempt")
    -- Explicit release edge; do not keep re-requesting D without releasing it.
    guarded(2, "release_movement_edge")
end

local function near_projectile()
    if enemy_obj_n == 0 then return false end
    -- Original source prediction includes object identity, hitboxes, velocity,
    -- acceleration and own motion. This is its policy estimate, not a hit oracle.
    if enemy_char == 5 then return obj_coming_in(200) end
    return obj_range_in(50,10)
end

local function graze()
    passive_graze_requests = passive_graze_requests + 1
    phase("source_graze", "original_object_threat_predictor")
    if y == 0 then
        if corner() or dis < 500 then
            attempt(corner() and ACT_UP or u_back, ACT_D, "graze_highjump")
        else
            -- Original far-distance graze, bounded before returning to retreat.
            emit(front, ACT_D, 4, "source_graze", "far_projectile_crossing")
            guarded(2, "graze_release")
        end
    elseif my_airEX >= 1 then
        -- Original Marisa landing/graze height bands (01_marisa_main.ai1609-1622).
        if y > 120 then
            emit(ACT_DOWN, ACT_D, 5, "graze_land", "original_marisa_height_band")
        elseif y > 84.9 then
            emit(d_back, ACT_D, 5, "graze_land", "original_marisa_diagonal_height_band")
        else
            phase("graze_airdash", "original_lvr44")
            lvr44()
        end
        guarded(2, "graze_release")
    else
        guarded(4, "air_resource_exhausted")
    end
end

local function probe_cooldown()
    local hp = math.max(0, math.min(my_hp, 10000))
    return math.random(45, 75) + math.floor((10000-hp)/75)
end

local function probe_attack(button, label)
    local hp = math.max(0, math.min(my_hp, 10000))
    next_probe = frame + probe_cooldown()
    if math.random() > 0.15 + 0.7*hp/10000 then
        passive_low_hp_guard_choices = passive_low_hp_guard_choices + 1
        guarded(6, "prefer_defense_over_probe")
        return
    end
    if button == ACT_B then
        passive_shot_attempts = passive_shot_attempts + 1
    else
        passive_melee_attempts = passive_melee_attempts + 1
    end
    emit(nil, button, 2, label, "idle_opponent_probe")
    guarded(3, "probe_release_and_defense")
end

function passive_run(name)
    if my_char ~= 1 then error("passive profiles currently require Marisa1") end
    create_thread("calculation")
    base_states()
    set_key_delay(0)
    set_data_delay(0)
    style_profile, style_phase, style_reason = name, "start", "new_match"
    style_phase_at, style_phase_age, style_transitions = frame, 0, 0
    passive_mode, passive_mode_reason, passive_mode_switches = "escape", "initial_retreat", 0
    passive_escape_attempts, passive_escape_failures, passive_escape_successes = 0, 0, 0
    passive_guard_failures, passive_source_guards, passive_graze_requests = 0, 0, 0
    passive_shot_attempts, passive_melee_attempts = 0, 0
    passive_low_hp_guard_choices, passive_quiet_resets = 0, 0
    passive_crush_entries, passive_crush_escape_attempts = 0, 0
    passive_rest_low = math.random(4) ~= 1
    next_probe = frame + math.random(45,75)
    old_hp = my_hp
    while true do
        feedback()
        if my_hp <= 0 or enemy_hp <= 0 then
            emit(nil,nil,1,"round_finished","hp_zero")
        elseif my_act == 97 or my_act == 98 then
            -- The original Marisa controller holds directional wakeup input for 20F.
            emit(wake_axis(),ACT_D,20,"wake_escape","toward_farther_board_edge")
        elseif my_act >= 50 and my_act < 200 then
            guarded(3,"respect_reaction_and_blockstun")
        elseif weather == 17 and y > 180 and my_airEX >= 1 and my_rei >= 400 then
            emit(d_back,ACT_D,5,"weather_land","scorching_sun")
            guarded(2,"landing_release")
        elseif crush_escape_budget > 0 and frame <= crush_escape_until
               and my_hp > 4000 and pending == nil and mobile()
               and (enemy_act < 300 or dis >= 240) and not near_projectile() then
            crush_escape_budget = crush_escape_budget - 1
            passive_crush_escape_attempts = passive_crush_escape_attempts + 1
            attempt(y == 0 and jump_escape_axis() or board_escape_axis(),
                    my_rei >= 400 and ACT_D or nil,"crush_recovery_escape")
        elseif passive_mode == "escape" and force_escape and mobile() then
            force_escape = false
            attempt(y == 0 and jump_escape_axis() or board_escape_axis(),
                    my_rei >= 400 and ACT_D or nil,"guard_failure_escape")
        elseif passive_mode == "guard" then
            if name == "responsive_keepaway" and my_hp > 4000 and mobile()
               and enemy_act < 300 and enemy_obj_n == 0 and dis > 240
               and frame-style_phase_at >= 120 then
                mode("escape", "quiet_window_after_guard")
                force_escape = false
                passive_quiet_resets = passive_quiet_resets + 1
                guarded(2, "guard_release_before_movement")
            elseif my_rei < 400 and enemy_act >= 300 and mobile() then
                mode("escape","guard_resource_pressure")
                attempt(jump_escape_axis(),ACT_D,"resource_escape")
            else
                guarded(4,"retain_successful_defense")
            end
        elseif not mobile() then
            guarded(4,"wait_for_mobility_window")
        elseif dis < 240 and dis_y < 180 and enemy_act >= 300 and weather ~= 13 then
            guarded(4,"source_melee_defense_before_movement")
        elseif near_projectile() and my_rei >= 400 then
            graze()
        elseif corner() and dis < 500 then
            if pending ~= nil then
                if y > ey+150 and my_airEX >= 1 and my_rei >= 500 then
                    emit(front,ACT_D,4,"corner_cross","vertical_separation_then_cross")
                    guarded(2,"cross_release")
                else
                    guarded(4,"wait_for_escape_feedback")
                end
            elseif y == 0 then
                attempt(ACT_UP,my_rei >= 500 and ACT_D or nil,"corner_highjump")
            elseif math.abs(y-ey)>150 and my_airEX >= 1 and my_rei>=500 then
                attempt(front,ACT_D,"corner_cross")
            else
                attempt(board_escape_axis(),nil,"corner_guarded_retreat")
            end
        elseif name == "responsive_keepaway" and frame >= next_probe
               and dis >= 500 and dis_y < 110 and y == 0 and my_act <= 10
               and my_rei >= 500 and enemy_act < 300 and enemy_obj_n == 0
               and is_dir_front then
            probe_attack(ACT_B, "idle_far_shot")
        elseif name == "responsive_keepaway" and frame >= next_probe
               and dis < 180 and dis_y < 90 and y == 0 and my_act <= 10
               and enemy_act < 300 and enemy_obj_n == 0 and is_dir_front then
            probe_attack(ACT_A, "idle_close_melee")
        elseif y > 0 then
            if dis < 420 and my_airEX >= 1 and my_rei >= 600 then
                emit(y > 270 and d_back or board_escape_axis(),ACT_D,5,"air_retreat","distance_and_air_resource")
                guarded(2,"flight_release")
            else
                emit(board_escape_axis(),nil,5,"air_guard_land","conserve_air_resources")
            end
        elseif dis < 360 and my_rei >= 600 then
            emit(jump_escape_axis(),ACT_D,4,"retreat_highjump","leave_pursuer_without_attacking")
            guarded(2,"jump_release")
        else
            emit(board_escape_axis(),nil,6,"retreat_walk","increase_distance_or_leave_near_wall")
        end
    end
end

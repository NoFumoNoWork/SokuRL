-- Handwritten opponent policies, not move-legality tables or BC labels.
-- Original API supplies inputs/state; each coroutine persists for a full match.

local last_frame = -1
local last_attack = -1000
local last_guard = -1000
local feints = 0
local shoot_low, shoot_high

local function watch()
    if frame ~= last_frame then
        last_frame = frame
        if enemy_act >= 300 and enemy_act < 700 then last_attack = frame end
        if my_act >= 150 and my_act <= 166 then last_guard = frame end
    end
    style_phase_age = frame - style_phase_at
end

local function phase(name, reason)
    if style_phase ~= name then
        style_phase = name
        style_phase_at = frame
        style_phase_age = 0
        style_transitions = style_transitions + 1
    end
    style_reason = reason
end

local function direction(name)
    if name == "toward" then return front end
    if name == "away" then return back end
    if name == "guard_low" then return d_back end
    if name == "jump_toward" then return u_front end
    if name == "jump_away" then return u_back end
    if name == "up" then return ACT_UP end
    if name == "down" then return ACT_DOWN end
    if name == "toward_down" then return d_front end
    if name ~= "neutral" then error("unknown style direction") end
    return nil
end

local function reacting()
    return my_act >= 50 and my_act < 200
end

local function hold(name, button, count, label, reason, allow_reaction)
    phase(label, reason)
    local facing = my_dir
    for i = 1, count do
        watch()
        if label == "patient_guard" and my_hitstop == 0 and my_act <= 10 and dis < 165 and dis_y < 100
           and enemy_act < 300 and (frame - last_attack <= 20 or frame - last_guard <= 20) then
            key_reset()
            return false
        end
        if not allow_reaction and (reacting() or my_hp <= 0 or enemy_hp <= 0 or my_dir ~= facing) then
            key_reset()
            return false
        end
        key_reset()
        local axis = direction(name)
        if axis ~= nil then key_on(axis) end
        if button ~= nil then key_on(button) end
        yield()
    end
    key_reset()
    return true
end

local function pulse(name, button, label, reason)
    if not hold(name, button, 2, label, reason) then return false end
    return hold("neutral", nil, 2, label, "release_edge")
end

local function ready()
    return my_hitstop == 0 and (my_act <= 10 or my_act == 200)
end

local function air_ready()
    return my_hitstop == 0 and (my_act <= 10 or (my_act >= 200 and my_act <= 226))
end

local function can_follow()
    return my_hitstop == 0 and my_act >= 300 and my_act < 700 and get_fflags(0, 32)
end

local function defend(count, label)
    if weather == 13 then
        -- Typhoon has armor rather than useful blocking; preserve evasion.
        return hold("away", my_rei >= 400 and ACT_D or nil, math.min(count, 4), "typhoon_evade", "armor_weather", true)
    end
    local axis = y == 0 and (math.random(10) <= 7 and "guard_low" or "away") or "away"
    return hold(axis, nil, count, label or "guard", "finite_guard_choice", true)
end

local function attack(label)
    if not is_dir_front then
        return hold("toward", nil, 3, "face_opponent", "opponent_behind")
    end
    if y > 0 then
        return pulse(ey < y - 35 and "down" or ey > y + 70 and "up" or "neutral", ACT_A, label, "air_geometry")
    end
    return pulse(dis < 95 and math.random(3) == 1 and "down" or "neutral", ACT_A, label, "close_melee")
end

local function safety()
    watch()
    if my_hp <= 0 or enemy_hp <= 0 then
        hold("neutral", nil, 1, "round_finished", "hp_zero", true)
        return true
    end
    if my_act == 97 or my_act == 98 or my_act == 197 or my_act == 198 or my_act == 199 then
        hold("away", ACT_D, 3, "wake_evade", "existing_tech_motion", true)
        return true
    end
    if reacting() then
        defend(3, "recover_guard")
        return true
    end
    if weather == 17 and y > 180 then
        hold("down", my_air < 2 and my_rei >= 400 and ACT_D or nil, 4, "weather_land", "scorching_sun")
        return true
    end
    return false
end

local function counter_guard()
    if ready() and dis < 165 and dis_y < 100 and (frame - last_attack <= 20 or frame - last_guard <= 20)
       and (enemy_act < 300 or weather == 13) then
        attack("counter_attempt")
    else
        -- No unprovoked attack: the student must initiate the interaction.
        defend(math.random(12, 28), "patient_guard")
    end
end

local function spacing_shooter()
    if dis < shoot_low then
        if (x < 100 or x > 1180) and y == 0 and ready() then
            hold("jump_toward", ACT_D, 4, "corner_escape", "spacing_wall")
        else
            hold("away", my_rei >= 400 and ACT_D or nil, 4, "retreat", "inside_spacing_band")
        end
    elseif dis > shoot_high then
        hold("toward", nil, math.random(8, 14), "reposition", "outside_spacing_band")
    elseif ready() and my_rei >= 400 and is_dir_front then
        pulse(math.random(3) == 1 and "toward" or "neutral", math.random(3) == 1 and ACT_C or ACT_B,
              "shoot", "self_initiated_zoning")
    elseif my_act >= 400 and my_act < 500 and y == 0 and my_rei >= 400 then
        hold("jump_away", nil, 4, "shoot_reposition", "own_shot_then_move")
    else
        defend(math.random(6, 12), "spacing_guard")
    end
end

local function feint()
    if not ready() then defend(4, "feint_recover"); return end
    if dis > 260 then
        hold("toward", dis > 450 and ACT_D or nil, math.random(6, 12), "feint_approach", "build_credible_threat")
    elseif enemy_act >= 300 and dis > 135 then
        hold("away", ACT_D, 4, "bait_retreat", "visible_attack")
        feints = feints + 1
    elseif frame - last_attack <= 20 and dis < 180 and dis_y < 100 then
        attack("bait_counter")
        feints = 0
    elseif feints < 2 and math.random(3) ~= 1 then
        defend(math.random(8, 18), "feint_stop")
        hold("away", nil, math.random(4, 8), "feint_step_back", "draw_a_response")
        feints = feints + 1
    elseif dis > 145 then
        hold("toward", ACT_D, 4, "commit_approach", "finite_feint_limit")
        feints = 2
    else
        attack("commit_attack")
        feints = 0
    end
end

local function pressure()
    if y > 0 then
        if air_ready() and dis < 170 and dis_y < 180 then attack("pressure_air")
        else hold("toward", nil, 5, "pressure_land", "return_to_ground") end
        return
    end
    if not ready() then defend(3, "pressure_recover"); return end
    if dis > 155 or ey > 110 then
        hold("toward", dis > 240 and ACT_D or nil, math.random(4, 8), "pressure_approach", "self_initiated_engagement")
        return
    end
    attack("pressure_entry")
    for i = 1, 24 do
        watch()
        if reacting() then return end
        if enemy_act >= 50 and enemy_act < 150 and dis < 175 and can_follow() then
            attack("pressure_hit_follow")
            if dis < 180 and can_follow() then attack("pressure_hit_follow") end
            return
        elseif enemy_act >= 150 and enemy_act <= 166 and can_follow() then
            if my_rei >= 400 and math.random(2) == 1 then
                pulse("down", ACT_B, "pressure_block_follow", "bounded_block_string")
            end
            defend(math.random(6, 12), "pressure_reset_guard")
            return
        elseif ready() then
            hold("away", nil, 5, "pressure_reset", "entry_finished")
            return
        end
        hold("neutral", nil, 1, "pressure_observe", "wait_for_actual_motion_feedback")
    end
    defend(6, "pressure_reset_guard")
end

local function air_ground()
    if y == 0 then
        if not ready() then defend(4, "ground_recover"); return end
        if dis < 145 and ey < 100 and math.random(3) == 1 then
            attack("ground_entry")
        else
            hold("toward", nil, math.random(6, 12), "ground_setup", "prepare_air_entry")
            hold(dis < 160 and "up" or "jump_toward", nil, 4, "jump_entry", "planned_air_ground_cycle")
        end
    elseif my_air >= 2 or my_rei < 300 then
        hold("neutral", nil, 8, "land", "air_resource_limit")
    elseif air_ready() and dis < 170 and dis_y < 180 then
        attack("air_melee")
    elseif air_ready() and dis < 520 and dis_y < 160 and my_rei >= 400 and is_dir_front then
        pulse("neutral", ACT_B, "air_shoot", "air_spacing")
    elseif dis > 180 and my_rei >= 400 then
        hold(y > ey + 160 and "toward_down" or "toward", ACT_D, 5, "air_approach", "height_and_distance")
    else
        hold("neutral", nil, 8, "land", "finish_air_segment")
    end
end

function style_run(name)
    if my_char ~= 1 then error("handwritten styles require Marisa1") end
    set_key_delay(0)
    set_data_delay(0)
    style_profile, style_phase, style_reason = name, "start", "new_match"
    style_phase_at, style_phase_age, style_transitions = frame, 0, 0
    shoot_low = math.random(300, 360)
    shoot_high = shoot_low + math.random(160, 210)
    local choose = {counter_guard=counter_guard, spacing_shooter=spacing_shooter,
                    feint=feint, pressure=pressure, air_ground=air_ground}
    if choose[name] == nil then error("unknown opponent style") end
    while true do
        if not safety() then choose[name]() end
    end
end

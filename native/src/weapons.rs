#![allow(dead_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeaponId {
    M1911,
    M14,
    Mp40,
    Ak74u,
    Stg44,
    Galil,
    Stakeout,
    Raygun,
}

impl WeaponId {
    pub const ALL: [WeaponId; 8] = [
        WeaponId::M1911,
        WeaponId::M14,
        WeaponId::Mp40,
        WeaponId::Ak74u,
        WeaponId::Stg44,
        WeaponId::Galil,
        WeaponId::Stakeout,
        WeaponId::Raygun,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            WeaponId::M1911 => 0,
            WeaponId::M14 => 1,
            WeaponId::Mp40 => 2,
            WeaponId::Ak74u => 3,
            WeaponId::Stg44 => 4,
            WeaponId::Galil => 5,
            WeaponId::Stakeout => 6,
            WeaponId::Raygun => 7,
        }
    }
}

/// Complete AAA weapon mechanical, ballistic, recoil, spread & handling specification.
/// Retains all legacy M0 public fields while adding deep CoD/Titanfall gunplay curves.
#[derive(Debug, Clone, Copy)]
pub struct WeaponSpec {
    pub id: WeaponId,
    pub name: &'static str,
    pub pap_name: &'static str,
    pub glb_path: &'static str,
    // Core lethality & fire rate
    pub damage: f32,
    pub headshot_mult: f32,
    pub limb_mult: f32,
    pub range_dropoff_start: f32,
    pub range_dropoff_end: f32,
    pub min_damage_ratio: f32,
    pub rpm: f32,
    pub mag_size: i32,
    pub max_reserve: i32,
    // Reload & handling timings
    pub reload_time: f32,
    pub tactical_reload_time: f32,
    pub empty_reload_time: f32,
    pub reload_mag_in_frac: f32,
    pub shell_by_shell: bool,
    pub shell_insert_time: f32,
    pub ads_in_time: f32,
    pub ads_out_time: f32,
    pub sprint_to_fire_time: f32,
    pub draw_time: f32,
    pub ads_fov_delta_deg: f32,
    pub ads_move_mult: f32,
    // Ballistics & dispersion
    pub automatic: bool,
    pub pellets: u8,
    pub spread_rad: f32,
    pub hip_spread_min: f32,
    pub hip_spread_max: f32,
    pub ads_spread: f32,
    pub bloom_per_shot: f32,
    pub bloom_decay_rate: f32,
    // Recoil pattern & recovery spring
    pub recoil_pitch: f32,
    pub recoil_yaw: f32,
    pub first_shot_kick_mult: f32,
    pub recoil_recovery_omega: f32,
    /// 8-shot directional recoil curve `(pitch_mult, yaw_dir_bias)` for authentic muscle memory.
    pub recoil_pattern: [(f32, f32); 8],
    // Impact, penetration & explosive splash
    pub penetration_count: u8,
    pub stagger_secs: f32,
    pub knockback_force: f32,
    pub splash_radius: f32,
    pub splash_damage_ratio: f32,
    // AI / economy metadata
    pub power_rating: f32,
    pub is_energy: bool,
}

pub fn get_weapon_spec(id: WeaponId) -> WeaponSpec {
    match id {
        WeaponId::M1911 => WeaponSpec {
            id,
            name: "M1911",
            pap_name: "MUSTANG MK.II",
            glb_path: "models/weapons/m1911.glb",
            damage: 56.0,
            headshot_mult: 2.7,
            limb_mult: 0.85,
            range_dropoff_start: 16.0,
            range_dropoff_end: 36.0,
            min_damage_ratio: 0.70,
            rpm: 420.0,
            mag_size: 8,
            max_reserve: 80,
            reload_time: 1.45,
            tactical_reload_time: 1.25,
            empty_reload_time: 1.50,
            reload_mag_in_frac: 0.62,
            shell_by_shell: false,
            shell_insert_time: 0.0,
            ads_in_time: 0.110,
            ads_out_time: 0.095,
            sprint_to_fire_time: 0.055,
            draw_time: 0.24,
            ads_fov_delta_deg: -10.0,
            ads_move_mult: 0.80,
            automatic: false,
            pellets: 1,
            spread_rad: 0.008,
            hip_spread_min: 0.008,
            hip_spread_max: 0.024,
            ads_spread: 0.0015,
            bloom_per_shot: 0.16,
            bloom_decay_rate: 4.5,
            recoil_pitch: 0.024,
            recoil_yaw: 0.006,
            first_shot_kick_mult: 1.12,
            recoil_recovery_omega: 20.0,
            recoil_pattern: [
                (1.00, 0.15),
                (1.00, -0.25),
                (0.95, 0.30),
                (1.00, -0.20),
                (1.05, 0.35),
                (0.95, -0.35),
                (1.00, 0.20),
                (1.05, -0.25),
            ],
            penetration_count: 1,
            stagger_secs: 0.14,
            knockback_force: 1.2,
            splash_radius: 0.0,
            splash_damage_ratio: 0.0,
            power_rating: 0.22,
            is_energy: false,
        },
        WeaponId::M14 => WeaponSpec {
            id,
            name: "M14",
            pap_name: "MNESIA DMR",
            glb_path: "models/weapons/m14.glb",
            damage: 132.0,
            headshot_mult: 3.1,
            limb_mult: 0.85,
            range_dropoff_start: 28.0,
            range_dropoff_end: 60.0,
            min_damage_ratio: 0.80,
            rpm: 330.0,
            mag_size: 10,
            max_reserve: 110,
            reload_time: 1.95,
            tactical_reload_time: 1.80,
            empty_reload_time: 2.10,
            reload_mag_in_frac: 0.65,
            shell_by_shell: false,
            shell_insert_time: 0.0,
            ads_in_time: 0.185,
            ads_out_time: 0.150,
            sprint_to_fire_time: 0.095,
            draw_time: 0.36,
            ads_fov_delta_deg: -16.0,
            ads_move_mult: 0.64,
            automatic: false,
            pellets: 1,
            spread_rad: 0.011,
            hip_spread_min: 0.011,
            hip_spread_max: 0.032,
            ads_spread: 0.0008,
            bloom_per_shot: 0.18,
            bloom_decay_rate: 4.0,
            recoil_pitch: 0.036,
            recoil_yaw: 0.006,
            first_shot_kick_mult: 1.22,
            recoil_recovery_omega: 17.5,
            recoil_pattern: [
                (1.00, 0.25),
                (1.05, 0.20),
                (1.00, -0.15),
                (1.05, 0.30),
                (0.95, 0.15),
                (1.00, -0.20),
                (1.05, 0.20),
                (1.00, -0.10),
            ],
            penetration_count: 2,
            stagger_secs: 0.28,
            knockback_force: 2.8,
            splash_radius: 0.0,
            splash_damage_ratio: 0.0,
            power_rating: 0.45,
            is_energy: false,
        },
        WeaponId::Mp40 => WeaponSpec {
            id,
            name: "MP40",
            pap_name: "AFTERBURNER",
            glb_path: "models/weapons/mp40.glb",
            damage: 84.0,
            headshot_mult: 2.2,
            limb_mult: 0.80,
            range_dropoff_start: 14.0,
            range_dropoff_end: 34.0,
            min_damage_ratio: 0.60,
            rpm: 560.0,
            mag_size: 32,
            max_reserve: 224,
            reload_time: 2.05,
            tactical_reload_time: 1.90,
            empty_reload_time: 2.25,
            reload_mag_in_frac: 0.64,
            shell_by_shell: false,
            shell_insert_time: 0.0,
            ads_in_time: 0.145,
            ads_out_time: 0.120,
            sprint_to_fire_time: 0.070,
            draw_time: 0.30,
            ads_fov_delta_deg: -11.0,
            ads_move_mult: 0.76,
            automatic: true,
            pellets: 1,
            spread_rad: 0.009,
            hip_spread_min: 0.009,
            hip_spread_max: 0.028,
            ads_spread: 0.0025,
            bloom_per_shot: 0.08,
            bloom_decay_rate: 4.2,
            recoil_pitch: 0.017,
            recoil_yaw: 0.008,
            first_shot_kick_mult: 1.08,
            recoil_recovery_omega: 19.0,
            recoil_pattern: [
                (1.00, 0.20),
                (0.95, -0.35),
                (1.00, 0.45),
                (0.90, -0.40),
                (0.95, -0.25),
                (1.00, 0.40),
                (0.90, 0.30),
                (0.95, -0.45),
            ],
            penetration_count: 1,
            stagger_secs: 0.12,
            knockback_force: 1.4,
            splash_radius: 0.0,
            splash_damage_ratio: 0.0,
            power_rating: 0.62,
            is_energy: false,
        },
        WeaponId::Ak74u => WeaponSpec {
            id,
            name: "AK-74u",
            pap_name: "AK-74FU2",
            glb_path: "models/weapons/ak74u.glb",
            damage: 96.0,
            headshot_mult: 2.3,
            limb_mult: 0.80,
            range_dropoff_start: 16.0,
            range_dropoff_end: 38.0,
            min_damage_ratio: 0.64,
            rpm: 660.0,
            mag_size: 30,
            max_reserve: 240,
            reload_time: 2.00,
            tactical_reload_time: 1.80,
            empty_reload_time: 2.15,
            reload_mag_in_frac: 0.62,
            shell_by_shell: false,
            shell_insert_time: 0.0,
            ads_in_time: 0.155,
            ads_out_time: 0.125,
            sprint_to_fire_time: 0.075,
            draw_time: 0.32,
            ads_fov_delta_deg: -11.0,
            ads_move_mult: 0.74,
            automatic: true,
            pellets: 1,
            spread_rad: 0.010,
            hip_spread_min: 0.010,
            hip_spread_max: 0.032,
            ads_spread: 0.0028,
            bloom_per_shot: 0.09,
            bloom_decay_rate: 4.0,
            recoil_pitch: 0.021,
            recoil_yaw: 0.009,
            first_shot_kick_mult: 1.18,
            recoil_recovery_omega: 18.0,
            // Iconic AK-74u pattern: sharp up-right climb on shots 1-4, then whips left!
            recoil_pattern: [
                (1.00, 0.55),
                (1.08, 0.65),
                (1.00, 0.45),
                (0.95, 0.25),
                (0.90, -0.60),
                (0.95, -0.75),
                (0.90, -0.45),
                (0.95, 0.35),
            ],
            penetration_count: 1,
            stagger_secs: 0.15,
            knockback_force: 1.7,
            splash_radius: 0.0,
            splash_damage_ratio: 0.0,
            power_rating: 0.70,
            is_energy: false,
        },
        WeaponId::Stg44 => WeaponSpec {
            id,
            name: "STG-44",
            pap_name: "SPATZ-447+",
            glb_path: "models/weapons/stg44.glb",
            damage: 112.0,
            headshot_mult: 2.5,
            limb_mult: 0.80,
            range_dropoff_start: 22.0,
            range_dropoff_end: 48.0,
            min_damage_ratio: 0.72,
            rpm: 600.0,
            mag_size: 30,
            max_reserve: 270,
            reload_time: 2.10,
            tactical_reload_time: 1.95,
            empty_reload_time: 2.30,
            reload_mag_in_frac: 0.66,
            shell_by_shell: false,
            shell_insert_time: 0.0,
            ads_in_time: 0.180,
            ads_out_time: 0.145,
            sprint_to_fire_time: 0.088,
            draw_time: 0.34,
            ads_fov_delta_deg: -14.0,
            ads_move_mult: 0.68,
            automatic: true,
            pellets: 1,
            spread_rad: 0.011,
            hip_spread_min: 0.011,
            hip_spread_max: 0.030,
            ads_spread: 0.0018,
            bloom_per_shot: 0.085,
            bloom_decay_rate: 4.0,
            recoil_pitch: 0.019,
            recoil_yaw: 0.007,
            first_shot_kick_mult: 1.14,
            recoil_recovery_omega: 18.5,
            // Steady up-left pull with disciplined cadence
            recoil_pattern: [
                (1.00, -0.35),
                (1.05, -0.45),
                (1.00, -0.25),
                (0.95, 0.20),
                (0.95, 0.35),
                (0.90, -0.30),
                (0.95, -0.40),
                (0.90, 0.25),
            ],
            penetration_count: 2,
            stagger_secs: 0.18,
            knockback_force: 2.0,
            splash_radius: 0.0,
            splash_damage_ratio: 0.0,
            power_rating: 0.78,
            is_energy: false,
        },
        WeaponId::Galil => WeaponSpec {
            id,
            name: "GALIL",
            pap_name: "LAMENTATION",
            glb_path: "models/weapons/galil.glb",
            damage: 136.0,
            headshot_mult: 2.6,
            limb_mult: 0.80,
            range_dropoff_start: 24.0,
            range_dropoff_end: 54.0,
            min_damage_ratio: 0.76,
            rpm: 690.0,
            mag_size: 35,
            max_reserve: 315,
            reload_time: 2.25,
            tactical_reload_time: 2.05,
            empty_reload_time: 2.45,
            reload_mag_in_frac: 0.67,
            shell_by_shell: false,
            shell_insert_time: 0.0,
            ads_in_time: 0.185,
            ads_out_time: 0.145,
            sprint_to_fire_time: 0.090,
            draw_time: 0.35,
            ads_fov_delta_deg: -14.0,
            ads_move_mult: 0.68,
            automatic: true,
            pellets: 1,
            spread_rad: 0.010,
            hip_spread_min: 0.010,
            hip_spread_max: 0.028,
            ads_spread: 0.0015,
            bloom_per_shot: 0.075,
            bloom_decay_rate: 4.2,
            recoil_pitch: 0.018,
            recoil_yaw: 0.007,
            first_shot_kick_mult: 1.12,
            recoil_recovery_omega: 19.0,
            // Tight vertical elite S-curve
            recoil_pattern: [
                (1.00, 0.25),
                (1.00, 0.35),
                (0.95, 0.15),
                (0.95, -0.30),
                (0.90, -0.35),
                (0.90, 0.20),
                (0.95, 0.30),
                (0.90, -0.25),
            ],
            penetration_count: 2,
            stagger_secs: 0.20,
            knockback_force: 2.2,
            splash_radius: 0.0,
            splash_damage_ratio: 0.0,
            power_rating: 0.88,
            is_energy: false,
        },
        WeaponId::Stakeout => WeaponSpec {
            id,
            name: "STAKEOUT",
            pap_name: "RAID BREACHER",
            glb_path: "models/weapons/stakeout.glb",
            damage: 64.0,
            headshot_mult: 1.9,
            limb_mult: 0.88,
            range_dropoff_start: 9.0,
            range_dropoff_end: 22.0,
            min_damage_ratio: 0.36,
            rpm: 92.0,
            mag_size: 6,
            max_reserve: 54,
            reload_time: 2.40,
            tactical_reload_time: 2.40,
            empty_reload_time: 2.65,
            reload_mag_in_frac: 0.50,
            shell_by_shell: true,
            shell_insert_time: 0.42,
            ads_in_time: 0.185,
            ads_out_time: 0.150,
            sprint_to_fire_time: 0.095,
            draw_time: 0.36,
            ads_fov_delta_deg: -9.0,
            ads_move_mult: 0.70,
            automatic: false,
            pellets: 8,
            spread_rad: 0.044,
            hip_spread_min: 0.044,
            hip_spread_max: 0.062,
            ads_spread: 0.028,
            bloom_per_shot: 0.30,
            bloom_decay_rate: 3.0,
            recoil_pitch: 0.056,
            recoil_yaw: 0.014,
            first_shot_kick_mult: 1.08,
            recoil_recovery_omega: 15.5,
            recoil_pattern: [
                (1.00, 0.30),
                (1.05, -0.35),
                (1.00, 0.40),
                (1.05, -0.30),
                (1.00, 0.25),
                (1.05, -0.40),
                (1.00, 0.35),
                (1.05, -0.25),
            ],
            penetration_count: 1,
            stagger_secs: 0.45,
            knockback_force: 5.4,
            splash_radius: 0.0,
            splash_damage_ratio: 0.0,
            power_rating: 0.66,
            is_energy: false,
        },
        WeaponId::Raygun => WeaponSpec {
            id,
            name: "RAY GUN",
            pap_name: "PORTER X2",
            glb_path: "models/weapons/raygun.glb",
            damage: 440.0,
            headshot_mult: 2.2,
            limb_mult: 0.90,
            range_dropoff_start: 100.0,
            range_dropoff_end: 120.0,
            min_damage_ratio: 1.0,
            rpm: 205.0,
            mag_size: 20,
            max_reserve: 160,
            reload_time: 2.20,
            tactical_reload_time: 2.10,
            empty_reload_time: 2.35,
            reload_mag_in_frac: 0.70,
            shell_by_shell: false,
            shell_insert_time: 0.0,
            ads_in_time: 0.145,
            ads_out_time: 0.120,
            sprint_to_fire_time: 0.075,
            draw_time: 0.30,
            ads_fov_delta_deg: -12.0,
            ads_move_mult: 0.78,
            automatic: false,
            pellets: 1,
            spread_rad: 0.005,
            hip_spread_min: 0.005,
            hip_spread_max: 0.016,
            ads_spread: 0.0010,
            bloom_per_shot: 0.14,
            bloom_decay_rate: 4.5,
            recoil_pitch: 0.022,
            recoil_yaw: 0.004,
            first_shot_kick_mult: 1.05,
            recoil_recovery_omega: 21.0,
            recoil_pattern: [
                (1.00, 0.10),
                (1.00, -0.15),
                (1.00, 0.15),
                (0.95, -0.10),
                (1.00, 0.10),
                (1.00, -0.15),
                (0.95, 0.15),
                (1.00, -0.10),
            ],
            penetration_count: 1,
            stagger_secs: 0.38,
            knockback_force: 4.2,
            splash_radius: 2.6,
            splash_damage_ratio: 0.55,
            power_rating: 0.98,
            is_energy: true,
        },
    }
}

pub fn parse_weapon_id(s: &str) -> WeaponId {
    match s {
        "m14" => WeaponId::M14,
        "mp40" => WeaponId::Mp40,
        "ak74u" => WeaponId::Ak74u,
        "stg44" => WeaponId::Stg44,
        "galil" => WeaponId::Galil,
        "stakeout" => WeaponId::Stakeout,
        "raygun" => WeaponId::Raygun,
        _ => WeaponId::M1911,
    }
}

#[derive(Debug, Clone)]
pub struct WeaponSlot {
    pub id: WeaponId,
    pub pap_tier: u8, // 0..3
    pub mag_ammo: i32,
    pub reserve_ammo: i32,
}

impl WeaponSlot {
    pub fn new(id: WeaponId) -> Self {
        let s = get_weapon_spec(id);
        Self {
            id,
            pap_tier: 0,
            mag_ammo: s.mag_size,
            reserve_ammo: s.max_reserve,
        }
    }

    #[inline]
    pub fn spec(&self) -> WeaponSpec {
        get_weapon_spec(self.id)
    }

    pub fn display_name(&self) -> String {
        let s = self.spec();
        match self.pap_tier {
            0 => s.name.to_string(),
            1 => format!("{} I", s.pap_name),
            2 => format!("{} II", s.pap_name),
            _ => format!("{} III", s.pap_name),
        }
    }

    pub fn damage(&self) -> f32 {
        let mult = match self.pap_tier {
            0 => 1.0,
            1 => 2.1,
            2 => 3.4,
            _ => 5.0,
        };
        self.spec().damage * mult
    }

    pub fn mag_size(&self) -> i32 {
        let mult = match self.pap_tier {
            0 => 1.0,
            1 => 1.5,
            2 => 1.8,
            _ => 2.1,
        };
        (self.spec().mag_size as f32 * mult).round() as i32
    }

    pub fn max_reserve(&self) -> i32 {
        let mult = match self.pap_tier {
            0 => 1.0,
            1 => 1.4,
            2 => 1.65,
            _ => 1.9,
        };
        (self.spec().max_reserve as f32 * mult).round() as i32
    }

    pub fn rpm(&self) -> f32 {
        let mult = match self.pap_tier {
            0 => 1.0,
            1 => 1.10,
            2 => 1.18,
            _ => 1.26,
        };
        self.spec().rpm * mult
    }

    /// Pack-a-Punch recoil reduction multiplier (Tier 0=1.0, I=0.84, II=0.72, III=0.62).
    #[inline]
    pub fn recoil_mult(&self) -> f32 {
        match self.pap_tier {
            0 => 1.0,
            1 => 0.84,
            2 => 0.72,
            _ => 0.62,
        }
    }

    /// Pack-a-Punch horizontal yaw stabilization bonus for automatic rifles & SMGs.
    #[inline]
    pub fn yaw_recoil_mult(&self) -> f32 {
        let base = self.recoil_mult();
        if self.pap_tier > 0 && self.spec().automatic {
            base * 0.68
        } else {
            base
        }
    }

    /// Pack-a-Punch ADS & reload handling speed boost (Tier 0=1.0, I=1.14, II=1.24, III=1.34).
    #[inline]
    pub fn handling_speed_mult(&self) -> f32 {
        match self.pap_tier {
            0 => 1.0,
            1 => 1.14,
            2 => 1.24,
            _ => 1.34,
        }
    }

    /// Effective headshot multiplier (MNESIA DMR gains +0.5x headshot bonus when Pack-a-Punched!).
    #[inline]
    pub fn effective_headshot_mult(&self) -> f32 {
        let s = self.spec();
        if self.id == WeaponId::M14 && self.pap_tier > 0 {
            s.headshot_mult + 0.5
        } else {
            s.headshot_mult
        }
    }

    /// Effective bullet penetration count (PaP adds +1 pierce on rifles/SMGs and M14 DMR!).
    #[inline]
    pub fn effective_penetration(&self) -> u8 {
        let s = self.spec();
        if self.pap_tier > 0 && (s.automatic || self.id == WeaponId::M14) {
            s.penetration_count.saturating_add(1)
        } else {
            s.penetration_count
        }
    }

    /// Effective explosive splash radius (Raygun Porter X2 expands to 3.6m; PaP Mustang Mk.II fires 2.2m explosive rounds!).
    #[inline]
    pub fn effective_splash_radius(&self) -> f32 {
        let s = self.spec();
        match (self.id, self.pap_tier) {
            (WeaponId::M1911, 1..) => 2.2 + (self.pap_tier.saturating_sub(1) as f32) * 0.35,
            (WeaponId::Raygun, 1..) => 3.6,
            _ => s.splash_radius,
        }
    }

    /// Effective explosive splash damage at epicenter.
    #[inline]
    pub fn effective_splash_damage(&self) -> f32 {
        let s = self.spec();
        match (self.id, self.pap_tier) {
            (WeaponId::M1911, 1..) => self.damage() * 0.65,
            (WeaponId::Raygun, _) => self.damage() * s.splash_damage_ratio,
            _ => 0.0,
        }
    }

    /// Whether self-damage from splash is nullified (Porter X2 & Mustang Mk.II Tier II+).
    #[inline]
    pub fn splash_safe_for_owner(&self) -> bool {
        match (self.id, self.pap_tier) {
            (WeaponId::Raygun, 1..) => true,
            (WeaponId::M1911, 2..) => true,
            _ => false,
        }
    }

    /// Effective choke spread multiplier (Raid Breacher Stakeout tightens choke by 18%).
    #[inline]
    pub fn spread_mult(&self) -> f32 {
        if self.id == WeaponId::Stakeout && self.pap_tier > 0 {
            0.82
        } else if self.pap_tier > 0 {
            0.92
        } else {
            1.0
        }
    }

    /// Effective knockback impulse (Porter X2 & Raid Breacher hit even harder).
    #[inline]
    pub fn effective_knockback(&self) -> f32 {
        let base = self.spec().knockback_force;
        match (self.id, self.pap_tier) {
            (WeaponId::Raygun, 1..) | (WeaponId::Stakeout, 1..) => base * 1.25,
            (_, 1..) => base * 1.12,
            _ => base,
        }
    }

    /// Effective reload duration accounting for empty vs tactical mag, Speed Cola, and PaP handling boost.
    pub fn effective_reload_duration(&self, is_empty: bool, speed_cola: bool) -> f32 {
        let s = self.spec();
        let base = if s.shell_by_shell {
            s.shell_insert_time
        } else if is_empty {
            s.empty_reload_time
        } else {
            s.tactical_reload_time
        };
        let speed_mult = self.handling_speed_mult() * if speed_cola { 1.72 } else { 1.0 };
        (base / speed_mult).max(0.18)
    }

    /// Shells inserted per cycle on shell-by-shell shotguns (Raid Breacher loads 2 shells per cycle!).
    #[inline]
    pub fn shells_per_insert(&self) -> i32 {
        if self.id == WeaponId::Stakeout && self.pap_tier > 0 {
            2
        } else {
            1
        }
    }

    pub fn refill_full(&mut self) {
        self.mag_ammo = self.mag_size();
        self.reserve_ammo = self.max_reserve();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_all_8_weapons_and_monotonic_pap_evolution() {
        for wid in WeaponId::ALL {
            let spec = get_weapon_spec(wid);
            assert!(spec.damage > 0.0 && spec.damage.is_finite());
            assert!(spec.rpm > 30.0 && spec.rpm.is_finite());
            assert!(spec.hip_spread_min > 0.0 && spec.hip_spread_min < spec.hip_spread_max);
            assert!(spec.ads_spread > 0.0 && spec.ads_spread <= spec.hip_spread_min);
            assert!(spec.recoil_pitch > 0.0 && spec.recoil_recovery_omega > 5.0);
            assert!(spec.reload_mag_in_frac > 0.2 && spec.reload_mag_in_frac < 0.95);
            assert!(spec.ads_fov_delta_deg < 0.0);

            let mut slot = WeaponSlot::new(wid);
            let mut prev_dmg = slot.damage();
            let mut prev_mag = slot.mag_size();
            let mut prev_rpm = slot.rpm();
            let mut prev_rec = slot.recoil_mult();
            for tier in 1..=3 {
                slot.pap_tier = tier;
                assert!(slot.damage() > prev_dmg, "{:?} T{} dmg", wid, tier);
                assert!(slot.mag_size() > prev_mag, "{:?} T{} mag", wid, tier);
                assert!(slot.rpm() > prev_rpm, "{:?} T{} rpm", wid, tier);
                assert!(slot.recoil_mult() < prev_rec, "{:?} T{} recoil", wid, tier);
                prev_dmg = slot.damage();
                prev_mag = slot.mag_size();
                prev_rpm = slot.rpm();
                prev_rec = slot.recoil_mult();
            }
        }
        // Signature PaP traits
        let mut m1911 = WeaponSlot::new(WeaponId::M1911);
        assert_eq!(m1911.effective_splash_radius(), 0.0);
        m1911.pap_tier = 1;
        assert!(m1911.effective_splash_radius() > 2.0);
        let mut stakeout = WeaponSlot::new(WeaponId::Stakeout);
        assert_eq!(stakeout.shells_per_insert(), 1);
        stakeout.pap_tier = 1;
        assert_eq!(stakeout.shells_per_insert(), 2);
    }
}

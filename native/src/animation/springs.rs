//! Critically Damped 2nd-Order Analytical Spring-Damper Physics (`SpringF32`, `SpringVec3`, `SpringQuat`).
//!
//! Unconditionally stable at any frame rate (30–360+ Hz), zero overshoot (`zeta = 1.0`),
//! and exponential-map `so(3)` quaternion integration (zero gimbal lock during 45° sprint cants,
//! 60° reload rolls, and diagonal melee knife arcs).

use bevy::prelude::*;

/// Exact natural stiffness frequency `omega_n` from desired half-life `h` (seconds to close 50% of error).
/// For critically damped `x'' + 2 w x' + w^2 (x - target) = 0`, `(1 + w t) e^(-w t) = 0.5` solves at `w * h ≈ 1.67834699`.
const CRIT_HALFLIFE_K: f32 = 1.678_347;

#[derive(Debug, Clone, Copy)]
pub struct SpringF32 {
    pub value: f32,
    pub vel: f32,
}

impl Default for SpringF32 {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl SpringF32 {
    #[inline]
    pub const fn new(initial: f32) -> Self {
        Self {
            value: initial,
            vel: 0.0,
        }
    }

    #[inline]
    pub fn impulse(&mut self, dv: f32) {
        self.vel += dv;
    }

    #[inline]
    pub fn reset(&mut self, val: f32) {
        self.value = val;
        self.vel = 0.0;
    }

    /// Analytical critically damped step toward `target` with half-life `half_life` seconds.
    #[inline]
    pub fn step(&mut self, target: f32, half_life: f32, dt: f32) -> f32 {
        if dt <= 0.0 {
            return self.value;
        }
        if half_life <= 1e-4 {
            self.value = target;
            self.vel = 0.0;
            return self.value;
        }
        let w = CRIT_HALFLIFE_K / half_life;
        let e = (-w * dt).exp();
        let dx = self.value - target;
        let temp = (self.vel + w * dx) * dt;
        self.value = target + (dx + temp) * e;
        self.vel = (self.vel - w * temp) * e;
        self.value
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SpringVec3 {
    pub value: Vec3,
    pub vel: Vec3,
}

impl Default for SpringVec3 {
    fn default() -> Self {
        Self::new(Vec3::ZERO)
    }
}

impl SpringVec3 {
    #[inline]
    pub const fn new(initial: Vec3) -> Self {
        Self {
            value: initial,
            vel: Vec3::ZERO,
        }
    }

    #[inline]
    pub fn impulse(&mut self, dv: Vec3) {
        self.vel += dv;
    }

    #[allow(dead_code)]
    #[inline]
    pub fn reset(&mut self, val: Vec3) {
        self.value = val;
        self.vel = Vec3::ZERO;
    }

    #[inline]
    pub fn step(&mut self, target: Vec3, half_life: f32, dt: f32) -> Vec3 {
        if dt <= 0.0 {
            return self.value;
        }
        if half_life <= 1e-4 {
            self.value = target;
            self.vel = Vec3::ZERO;
            return self.value;
        }
        let w = CRIT_HALFLIFE_K / half_life;
        let e = (-w * dt).exp();
        let dx = self.value - target;
        let temp = (self.vel + dx * w) * dt;
        self.value = target + (dx + temp) * e;
        self.vel = (self.vel - temp * w) * e;
        self.value
    }
}

/// Critically damped quaternion spring operating in tangent-space `so(3)` via shortest-arc
/// axis-angle logarithm & exponential map (zero gimbal lock at arbitrary orientations).
#[derive(Debug, Clone, Copy)]
pub struct SpringQuat {
    pub value: Quat,
    /// Angular velocity in target-local radians/sec (`so(3)` vector).
    pub ang_vel: Vec3,
}

impl Default for SpringQuat {
    fn default() -> Self {
        Self::new(Quat::IDENTITY)
    }
}

impl SpringQuat {
    #[inline]
    pub const fn new(initial: Quat) -> Self {
        Self {
            value: initial,
            ang_vel: Vec3::ZERO,
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub fn impulse(&mut self, d_ang_vel: Vec3) {
        self.ang_vel += d_ang_vel;
    }

    #[allow(dead_code)]
    #[inline]
    pub fn reset(&mut self, val: Quat) {
        self.value = val.normalize();
        self.ang_vel = Vec3::ZERO;
    }

    #[inline]
    pub fn step(&mut self, target: Quat, half_life: f32, dt: f32) -> Quat {
        if dt <= 0.0 {
            return self.value;
        }
        let tgt = target.normalize();
        if half_life <= 1e-4 {
            self.value = tgt;
            self.ang_vel = Vec3::ZERO;
            return self.value;
        }
        // Compute shortest-arc rotation error q_err = tgt^-1 * cur in tangent space
        let mut q_err = tgt.conjugate() * self.value;
        if q_err.w < 0.0 {
            q_err = -q_err;
        }
        let err_vec = quat_to_rotvec(q_err);

        let w = CRIT_HALFLIFE_K / half_life;
        let e = (-w * dt).exp();
        let temp = (self.ang_vel + err_vec * w) * dt;
        let next_err = (err_vec + temp) * e;
        self.ang_vel = (self.ang_vel - temp * w) * e;

        self.value = (tgt * rotvec_to_quat(next_err)).normalize();
        self.value
    }
}

/// Converts unit quaternion (with `w >= 0`) to shortest-arc axis-angle rotation vector `theta * axis`.
#[inline]
fn quat_to_rotvec(q: Quat) -> Vec3 {
    let v = Vec3::new(q.x, q.y, q.z);
    let sin_half = v.length();
    if sin_half < 1e-6 {
        return v * 2.0;
    }
    let half_angle = sin_half.atan2(q.w.max(0.0));
    v * (2.0 * half_angle / sin_half)
}

/// Exponential map from `so(3)` rotation vector `theta * axis` back to unit `Quat`.
#[inline]
fn rotvec_to_quat(rv: Vec3) -> Quat {
    let theta = rv.length();
    if theta < 1e-6 {
        return Quat::from_xyzw(rv.x * 0.5, rv.y * 0.5, rv.z * 0.5, 1.0).normalize();
    }
    let half = theta * 0.5;
    let s = half.sin() / theta;
    Quat::from_xyzw(rv.x * s, rv.y * s, rv.z * s, half.cos())
}

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critically_damped_scalar_has_zero_overshoot_and_exact_halflife() {
        let mut s = SpringF32::new(0.0);
        let hl = 0.08;
        // Step at 1/240s for exactly one half-life -> should reach ~0.50 with zero overshoot!
        for _ in 0..192 {
            s.step(1.0, hl, hl / 192.0);
            assert!(s.value <= 1.0001, "overshoot detected: {}", s.value);
        }
        assert!(
            (s.value - 0.5).abs() < 0.005,
            "expected ~0.50 after 1 half-life, got {}",
            s.value
        );
        // Step 10 more half-lives -> converged cleanly to 1.0
        for _ in 0..100 {
            s.step(1.0, hl, 0.01);
            assert!(s.value <= 1.0001);
        }
        assert!((s.value - 1.0).abs() < 1e-3);
    }

    #[test]
    fn spring_is_framerate_invariant_between_60hz_and_240hz() {
        let mut s60 = SpringVec3::new(Vec3::ZERO);
        s60.impulse(Vec3::new(0.0, 0.2, 1.5));
        for _ in 0..12 {
            s60.step(Vec3::new(0.1, -0.05, -0.3), 0.055, 1.0 / 60.0);
        }

        let mut s240 = SpringVec3::new(Vec3::ZERO);
        s240.impulse(Vec3::new(0.0, 0.2, 1.5));
        for _ in 0..48 {
            s240.step(Vec3::new(0.1, -0.05, -0.3), 0.055, 1.0 / 240.0);
        }

        assert!(
            (s60.value - s240.value).length() < 1e-4,
            "60Hz {:?} vs 240Hz {:?} diverged!",
            s60.value,
            s240.value
        );
    }

    #[test]
    fn spring_quat_converges_across_large_angle_without_gimbal_lock() {
        let mut sq = SpringQuat::new(Quat::IDENTITY);
        let target = Quat::from_euler(EulerRot::YXZ, 0.85, -0.65, 1.10);
        for _ in 0..60 {
            sq.step(target, 0.05, 1.0 / 60.0);
        }
        let dot = sq.value.dot(target).abs();
        assert!(dot > 0.9999, "SpringQuat failed to converge: dot={}", dot);
    }
}

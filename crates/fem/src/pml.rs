//! The perfectly matched layer of open electromagnetic problems (RFC 0001, phase 4): the
//! complex coordinate stretch and the anisotropic medium it makes, for slabs on a box's faces and
//! for the outer shell of a sphere.
//!
//! **Stretch.** Across a layer of thickness d, at the depth fraction ξ ∈ [0, 1] from its inner
//! face, the coordinate normal to it is stretched by s(ξ) = 1 − j σ(ξ)/k₀ with the profile
//! σ(ξ) = σ₀ ξ² (W. C. Chew, W. H. Weedon, *A 3D perfectly matched medium from modified Maxwell's
//! equations with stretched coordinates*, Microwave Opt. Technol. Lett. 7(13):599–604, 1994; the
//! polynomial grading from J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed.,
//! Wiley 2014, §9.6). A wave e^{−jk₀x} entering at normal incidence is damped by
//! e^{−∫σ dx} = e^{−σ₀ d/3} on the way in and as much on the way back, so the layer backed by a
//! perfect conductor reflects R = e^{−2σ₀ d/3} before discretisation: σ₀ = 3 ln(1/R) / (2d)
//! ([`Profile::new`]). The stretch divided by k₀ makes the attenuation the same at every
//! frequency.
//!
//! **Box.** With stretches s_x, s_y, s_z (1 outside the slabs along that axis), the layer is the
//! uniaxial medium εᵣΛ, μᵣΛ with Λ = diag(s_y s_z / s_x, s_z s_x / s_y, s_x s_y / s_z)
//! (Z. S. Sacks, D. M. Kingsland, R. Lee, J.-F. Lee, *A perfectly matched anisotropic absorber
//! for use as an absorbing boundary condition*, IEEE Trans. Antennas Propag. 43(12):1460–1463,
//! 1995) ([`box_tensor`]): diagonal in the global axes, so its element matrices are those of
//! [`crate::nedelec::EdgeTet::curl_curl_complex`] and [`crate::nedelec::EdgeTet::mass_complex`].
//!
//! **Sphere.** Stretching the radius alone, r → r̃ = r + (1/jk₀) ∫_{r₀}^{r} σ dr' =
//! r − j(σ₀/k₀) d ξ³/3, ξ = (r − r₀)/d, is the medium of Λ = (r̃/r)² s_r⁻¹ r̂r̂ + s_r (I − r̂r̂)
//! (F. L. Teixeira, W. C. Chew, *Systematic derivation of anisotropic PML absorbing media in
//! cylindrical and spherical coordinates*, IEEE Microwave Guided Wave Lett. 7(11):371–373, 1997)
//! ([`Shell::tensor`]). Its axes turn with r̂ inside an element, so its element matrices are
//! integrated point by point ([`crate::nedelec::EdgeTet::weighted`]).
//!
//! Adapted from EMCraft's `crates/solver/src/driven/pml.rs` (MIT OR Apache-2.0, by this
//! module's author).

use num_complex::Complex64;

use crate::frame::Vec3;
use crate::{Error, Result};

/// A symmetric 3 × 3 complex tensor, row-major.
pub type Tensor = [[Complex64; 3]; 3];

/// The identity tensor.
pub const IDENTITY: Tensor = {
    let (o, z) = (Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0));
    [[o, z, z], [z, o, z], [z, z, o]]
};

/// A layer's grading: its thickness and the strength σ₀ of its profile σ₀ ξ².
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Profile {
    thickness: f64,
    sigma0: f64,
}

impl Profile {
    /// The profile of a layer `thickness` thick (m) designed to reflect `reflection` at normal
    /// incidence before discretisation: σ₀ = 3 ln(1/R) / (2d). Refused unless the thickness is
    /// finite and above zero and 0 < R < 1.
    pub fn new(thickness: f64, reflection: f64) -> Result<Profile> {
        if !(thickness.is_finite() && thickness > 0.0) {
            return Err(Error::Invalid(format!("a perfectly matched layer's thickness is finite and above zero, got {thickness}")));
        }
        if !(reflection > 0.0 && reflection < 1.0) {
            return Err(Error::Invalid(format!("a perfectly matched layer's design reflection lies between 0 and 1, got {reflection}")));
        }
        let sigma0 = 3.0 * libm::log(1.0 / reflection) / (2.0 * thickness);
        if !sigma0.is_finite() {
            return Err(Error::Invalid(format!("a perfectly matched layer {thickness} m thick cannot reflect as little as {reflection}")));
        }
        Ok(Profile { thickness, sigma0 })
    }

    /// The thickness, m.
    pub fn thickness(&self) -> f64 {
        self.thickness
    }

    /// σ₀, 1/m.
    pub fn sigma0(&self) -> f64 {
        self.sigma0
    }

    /// s(ξ) = 1 − j(σ₀/k₀)ξ² at the depth fraction ξ (clamped to [0, 1]: no stretch before the
    /// layer, its last value beyond it).
    pub fn stretch(&self, xi: f64, k0: f64) -> Result<Complex64> {
        let g = self.sigma0 / wavenumber(k0)?;
        let xi = xi.clamp(0.0, 1.0);
        Ok(Complex64::new(1.0, -g * xi * xi))
    }
}

/// k₀, checked: the stretch divides by it.
fn wavenumber(k0: f64) -> Result<f64> {
    if k0.is_finite() && k0 > 0.0 {
        Ok(k0)
    } else {
        Err(Error::Invalid(format!("a perfectly matched layer needs a wavenumber above zero, got {k0}")))
    }
}

/// The diagonal of Λ for the slabs on a box's faces, `depth` the depth fraction into the slabs
/// along x, y and z (0 outside them along that axis).
pub fn box_tensor(profile: &Profile, depth: Vec3, k0: f64) -> Result<[Complex64; 3]> {
    let [sx, sy, sz] = [profile.stretch(depth[0], k0)?, profile.stretch(depth[1], k0)?, profile.stretch(depth[2], k0)?];
    Ok([sy * sz / sx, sz * sx / sy, sx * sy / sz])
}

/// The layer outside the sphere of radius `inner` about `centre`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shell {
    pub centre: Vec3,
    pub inner: f64,
    pub profile: Profile,
}

impl Shell {
    /// Λ's radial and transverse parts (a, b) at radius `r`: a = (r̃/r)² / s_r, b = s_r; (1, 1)
    /// inside the inner sphere.
    pub fn stretches(&self, r: f64, k0: f64) -> Result<(Complex64, Complex64)> {
        let d = self.profile.thickness;
        let xi = ((r - self.inner) / d).clamp(0.0, 1.0);
        let s = self.profile.stretch(xi, k0)?;
        if !(xi > 0.0 && r > 0.0) {
            return Ok((Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)));
        }
        let g = self.profile.sigma0 / k0;
        let q = Complex64::new(r, -g * d * xi * xi * xi / 3.0) / r;
        Ok((q * q / s, s))
    }

    /// Λ and Λ⁻¹ at `p`: Λ = a r̂r̂ + b (I − r̂r̂), Λ⁻¹ = r̂r̂/a + (I − r̂r̂)/b.
    pub fn tensor(&self, p: Vec3, k0: f64) -> Result<(Tensor, Tensor)> {
        let d = [p[0] - self.centre[0], p[1] - self.centre[1], p[2] - self.centre[2]];
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let (a, b) = self.stretches(r, k0)?;
        let rhat = if r > 0.0 { d.map(|x| x / r) } else { [0.0; 3] };
        let of = |radial: Complex64, transverse: Complex64| -> Tensor {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let rr = rhat[i] * rhat[j];
                    let delta = if i == j { 1.0 } else { 0.0 };
                    radial * rr + transverse * (delta - rr)
                })
            })
        };
        Ok((of(a, b), of(1.0 / a, 1.0 / b)))
    }
}

/// diag(v) as a tensor.
pub fn diagonal(v: [Complex64; 3]) -> Tensor {
    let z = Complex64::new(0.0, 0.0);
    [[v[0], z, z], [z, v[1], z], [z, z, v[2]]]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Complex64, b: Complex64) -> bool {
        (a - b).norm() <= 1e-15 * b.norm().max(1.0)
    }

    #[test]
    fn the_profile_reflects_what_it_is_designed_for() {
        // e^{−2σ₀d/3} = R, to rounding.
        for (d, r) in [(0.008, 1e-6), (1.0, 1e-3), (0.25, 0.5)] {
            let p = Profile::new(d, r).unwrap();
            assert!(((-2.0 * p.sigma0() * d / 3.0).exp() / r - 1.0).abs() < 1e-14, "{d} {r}");
        }
        for (d, r) in [(0.0, 1e-6), (-1.0, 1e-6), (f64::NAN, 1e-6), (f64::INFINITY, 1e-6), (1.0, 0.0), (1.0, 1.0), (1.0, f64::NAN), (5e-324, 1e-300)]
        {
            assert!(Profile::new(d, r).is_err(), "{d} {r}");
        }
    }

    #[test]
    fn the_stretch_grows_with_the_square_of_the_depth() {
        let p = Profile::new(0.5, 1e-6).unwrap();
        let k0 = 2.0;
        assert_eq!(p.stretch(0.0, k0).unwrap(), Complex64::new(1.0, 0.0));
        assert!(close(p.stretch(0.5, k0).unwrap(), Complex64::new(1.0, -p.sigma0() / k0 * 0.25)));
        // Clamped: before the layer none, beyond it its last value.
        assert_eq!(p.stretch(-1.0, k0).unwrap(), Complex64::new(1.0, 0.0));
        assert_eq!(p.stretch(3.0, k0).unwrap(), p.stretch(1.0, k0).unwrap());
        for k0 in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(p.stretch(0.5, k0).is_err(), "{k0}");
        }
    }

    #[test]
    fn a_box_slab_is_the_uniaxial_medium_of_its_normal() {
        let p = Profile::new(0.5, 1e-6).unwrap();
        let k0 = 3.0;
        // Outside every slab: vacuum.
        assert_eq!(box_tensor(&p, [0.0; 3], k0).unwrap(), [Complex64::new(1.0, 0.0); 3]);
        // In the slab normal to x only: diag(1/s, s, s).
        let s = p.stretch(0.7, k0).unwrap();
        let l = box_tensor(&p, [0.7, 0.0, 0.0], k0).unwrap();
        assert!(close(l[0], 1.0 / s) && close(l[1], s) && close(l[2], s), "{l:?}");
        // In a corner the stretches multiply: Λ_x = s_y s_z / s_x.
        let (sx, sy, sz) = (p.stretch(0.2, k0).unwrap(), p.stretch(0.5, k0).unwrap(), p.stretch(0.9, k0).unwrap());
        let l = box_tensor(&p, [0.2, 0.5, 0.9], k0).unwrap();
        assert!(close(l[0], sy * sz / sx) && close(l[1], sz * sx / sy) && close(l[2], sx * sy / sz), "{l:?}");
    }

    #[test]
    fn the_spherical_stretch_is_the_closed_form() {
        let shell = Shell { centre: [0.0; 3], inner: 1.0, profile: Profile::new(0.5, 1e-6).unwrap() };
        let (k0, g) = (2.0, shell.profile.sigma0() / 2.0);
        // Inside the inner sphere: none.
        assert_eq!(shell.stretches(0.5, k0).unwrap(), (Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)));
        // Halfway in: s = 1 − j(σ₀/k₀)ξ², r̃ = r − j(σ₀/k₀)dξ³/3.
        let (a, b) = shell.stretches(1.25, k0).unwrap();
        let s = Complex64::new(1.0, -g * 0.25);
        let q = Complex64::new(1.25, -g * 0.5 * 0.125 / 3.0) / 1.25;
        assert!(close(b, s) && close(a, q * q / s), "{a} {b}");
        // Beyond the outer radius the stretch stays at its last value.
        assert_eq!(shell.stretches(2.0, k0).unwrap().1, shell.stretches(1.5, k0).unwrap().1);
    }

    #[test]
    fn the_spherical_tensor_is_radial_and_transverse() {
        let shell = Shell { centre: [0.1, -0.2, 0.3], inner: 1.0, profile: Profile::new(0.5, 1e-6).unwrap() };
        let k0 = 2.0;
        let rhat = [0.48, 0.6, 0.64];
        let p = [0.1 + 1.3 * rhat[0], -0.2 + 1.3 * rhat[1], 0.3 + 1.3 * rhat[2]];
        let (a, b) = shell.stretches(1.3, k0).unwrap();
        let (l, inv) = shell.tensor(p, k0).unwrap();
        let apply = |t: &Tensor, v: Vec3| -> [Complex64; 3] { std::array::from_fn(|i| (0..3).map(|j| t[i][j] * v[j]).sum()) };
        // r̂ is an eigenvector with a, a tangent one with b, and Λ⁻¹ Λ = I.
        let along = apply(&l, rhat);
        let tangent = [0.8, 0.0, -0.6];
        let across = apply(&l, tangent);
        for i in 0..3 {
            assert!(close(along[i], a * rhat[i]) && close(across[i], b * tangent[i]), "{i}");
            for j in 0..3 {
                let product: Complex64 = (0..3).map(|k| inv[i][k] * l[k][j]).sum();
                assert!((product - IDENTITY[i][j]).norm() < 1e-14, "{i} {j} {product}");
            }
        }
    }
}

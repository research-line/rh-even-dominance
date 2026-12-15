import Mathlib.NumberTheory.LSeries.SumCoeff
import Mathlib.NumberTheory.LSeries.ZetaZeros
import Mathlib.Analysis.MellinTransform
import EchoCheck

open Set Filter MeasureTheory Asymptotics Complex
open scoped Topology Real
noncomputable section
namespace EchoAudit
open EchoRH

/- Audit of the two EchoRH assumptions. No use of the RH theorem or
   of either axiom from that project. Only the original definitions
   and elementary implications are needed. See the #print commands.

   The fractional-part integral follows by partial summation, then
   analytic continuation on the half-plane Re s > 0. The argument
   locating nontrivial zeros in the strip also appears in OAI's
   NumberTheory/ExtendedRiemannHypothesis/Rational.lean. We use only
   Mathlib for the strip proof below and import no OAI results. -/

private def rem1 (x : ℝ) : ℂ :=
  (Ioi (1:ℝ)).indicator (fun t => (t:ℂ) - (⌊t⌋₊:ℂ)) x

private lemma rem1_bd (t : ℝ) : ‖rem1 t‖ ≤ 1 := by
  by_cases ht : 1 < t
  · have hn := Nat.floor_le (zero_le_one.trans ht.le)
    have h := Nat.lt_floor_add_one t
    rw [rem1, indicator_of_mem (show t ∈ Ioi (1:ℝ) from ht), ← Complex.ofReal_natCast, ← Complex.ofReal_sub,
      Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hn)]
    linarith
  · simp [rem1, show t ∉ Ioi (1:ℝ) from ht]

private lemma rem1_loc : LocallyIntegrableOn rem1 (Ioi 0) := by
  have hm : Measurable rem1 := by
    unfold rem1
    apply Measurable.indicator _ measurableSet_Ioi
    fun_prop
  refine LocallyIntegrable.locallyIntegrableOn ?_ _
  intro x
  obtain ⟨s, hs, hI⟩ := locallyIntegrable_const (μ := volume) (1:ℝ) x
  exact ⟨s, hs, hI.mono' hm.aestronglyMeasurable (Eventually.of_forall rem1_bd)⟩

private lemma rem1_top : rem1 =O[atTop] fun t => t ^ (-(0:ℝ)) :=
  isBigO_of_le _ (by intro t; simpa using rem1_bd t)

private lemma rem1_bot (b : ℝ) : rem1 =O[𝓝[>] 0] fun t => t ^ (-b) := by
  refine IsBigO.of_bound 1 ?_
  filter_upwards [mem_nhdsWithin_of_mem_nhds (gt_mem_nhds (zero_lt_one : (0:ℝ)<1))] with x hx
  have h : x ∉ Ioi (1:ℝ) := not_lt.mpr (le_of_lt (show x < 1 from hx))
  simp [rem1, h]

private lemma rem1_dif {s : ℂ} (h : 0 < s.re) :
    DifferentiableAt ℂ (mellin rem1) (-s) :=
  mellin_differentiableAt_of_isBigO_rpow rem1_loc rem1_top
    (by simpa) (rem1_bot ((-s).re - 1)) (by linarith)

private lemma cutoff {s : ℂ} (h : 0 < s.re) :
    IntegrableOn (fun t : ℝ => (t : ℂ) ^ (-s - 1) * rem1 t) (Ioi 0) := by
  simpa only [MellinConvergent, smul_eq_mul] using
    (mellinConvergent_of_isBigO_rpow rem1_loc rem1_top
      (show (-s).re < 0 by simpa) (rem1_bot ((-s).re - 1)) (by linarith))

private lemma cut_eq (s : ℂ) :
    mellin rem1 (-s) = ∫ t : ℝ in Ioi 1, (t : ℂ) ^ (-s - 1) * rem1 t := by
  have he : (fun t : ℝ => (t : ℂ) ^ (-s - 1) * rem1 t) =
      (Ioi (1:ℝ)).indicator (fun t => (t : ℂ) ^ (-s - 1) * rem1 t) := by
    funext t
    by_cases h : t ∈ Ioi (1:ℝ) <;> simp [h, rem1]
  unfold mellin
  simp only [smul_eq_mul]
  conv_lhs => rw [he]
  rw [setIntegral_indicator measurableSet_Ioi, Ioi_inter_Ioi, max_eq_right zero_le_one]

private lemma zeta_formula_right {s : ℂ} (h : 1 < s.re) :
    riemannZeta s = s * (1 / (s - 1) - mellin rem1 (-s)) := by
  have hO : (fun n : ℕ => ∑ _k ∈ Finset.Icc 1 n, ‖(1:ℂ)‖) =O[atTop]
      fun n => (n : ℝ) ^ (1:ℝ) := by
    apply isBigO_of_le
    simp [Nat.card_Icc]
  have hL := LSeries_eq_mul_integral' (1 : ℕ → ℂ) zero_le_one h hO
  rw [LSeries_one_eq_riemannZeta h] at hL
  rw [hL, cut_eq]
  congr 1
  have hns : (-s).re < -1 := by simpa
  have hi : (∫ t : ℝ in Ioi 1, (t : ℂ) ^ (-s)) = 1 / (s - 1) := by
    rw [integral_Ioi_cpow_of_lt hns zero_lt_one, ofReal_one, one_cpow,
      show -s + 1 = -(s - 1) by ring, neg_div_neg_eq]
  rw [← hi, ← integral_sub (integrableOn_Ioi_cpow_of_lt hns zero_lt_one)
    ((cutoff (zero_lt_one.trans h)).mono_set (Ioi_subset_Ioi zero_le_one))]
  refine setIntegral_congr_fun measurableSet_Ioi ?_
  intro t ht
  have ht0 : (t:ℂ) ≠ 0 := ofReal_ne_zero.mpr (zero_lt_one.trans ht).ne'
  have he : (t:ℂ) ^ (-s - 1) * t = (t:ℂ) ^ (-s) := by
    simpa using (cpow_add (-s - 1) 1 ht0).symm
  simp only [Pi.one_apply, Finset.sum_const, nsmul_eq_mul, Nat.card_Icc,
    Nat.add_sub_cancel, mul_one, rem1, indicator_of_mem ht]
  rw [← he, show -(s+1) = -s - 1 by ring]
  ring

private lemma product_formula {s : ℂ} (h : 0 < s.re) :
    riemannZeta₁ s = s * (1 - (s-1) * mellin rem1 (-s)) := by
  let U := {z : ℂ | 0 < z.re}
  have op : IsOpen U := isOpen_lt continuous_const continuous_re
  have ha : AnalyticOnNhd ℂ (fun z : ℂ => z * (1 - (z-1) * mellin rem1 (-z))) U := by
    apply DifferentiableOn.analyticOnNhd _ op
    intro z hz
    have H : DifferentiableAt ℂ (fun t : ℂ => mellin rem1 (-t)) z :=
      (rem1_dif (show 0 < z.re from hz)).comp z (differentiableAt_id.neg)
    apply DifferentiableAt.differentiableWithinAt
    exact differentiableAt_id.mul (differentiableAt_const _ |>.sub
      ((differentiableAt_id.sub_const 1).mul H))
  have hc : AnalyticOnNhd ℂ riemannZeta₁ U :=
    differentiable_riemannZeta₁.differentiableOn.analyticOnNhd op
  refine hc.eqOn_of_preconnected_of_eventuallyEq
    ha (convex_halfSpace_re_gt 0).isPreconnected (z₀:=2) (by simp [U]) ?_ h
  filter_upwards [(isOpen_lt continuous_const continuous_re).mem_nhds
    (show (2:ℂ) ∈ {z : ℂ | 1 < z.re} by simp)] with z hz
  have hn : z - 1 ≠ 0 := sub_ne_zero.mpr (by rintro rfl; simp at hz)
  have he := zeta_formula_right (show 1 < z.re from hz)
  rw [riemannZeta_eq_inv_sub_mul (sub_ne_zero.mp hn)] at he
  calc
    riemannZeta₁ z = (z - 1) * ((z - 1)⁻¹ * riemannZeta₁ z) :=
      (mul_inv_cancel_left₀ hn _).symm
    _ = _ := by
      rw [he]
      field_simp

private lemma re_nonneg {z : ℂ} (h : 0 < z.re) (hi : z.im = 0) :
    0 ≤ (mellin rem1 (-z)).re := by
  have hh := cutoff h
  have eq : (mellin rem1 (-z)).re = ∫ t : ℝ in Ioi 0,
      ((t : ℂ) ^ (-z - 1) * rem1 t).re := by
    simpa only [mellin, smul_eq_mul] using! (integral_re hh).symm
  rw [eq]
  apply setIntegral_nonneg measurableSet_Ioi
  intro t ht
  have hz : -z - 1 = ((-z.re - 1 : ℝ) : ℂ) := by apply Complex.ext <;> simp [hi]
  rw [hz, ← ofReal_cpow (le_of_lt ht)]
  by_cases hn : t ∈ Ioi (1:ℝ)
  · rw [rem1, indicator_of_mem hn, ← ofReal_natCast, ← ofReal_sub, ← ofReal_mul, ofReal_re]
    exact mul_nonneg (Real.rpow_nonneg (le_of_lt ht) _)
      (sub_nonneg.mpr (Nat.floor_le (le_of_lt ht)))
  · simp [rem1, hn]

private lemma in_strip {z : ℂ} (hz : IsNontrivialZetaZero z) :
    0 < z.re ∧ z.re < 1 := by
  have h1 : z.re < 1 := lt_of_not_ge (fun h => riemannZeta_ne_zero_of_one_le_re h hz.1)
  have h0 : z ≠ 0 := by
    rintro rfl
    have := hz.1
    norm_num [riemannZeta_zero] at this
  have hg : Gammaℝ z ≠ 0 := by
    intro hg
    obtain ⟨n, hn⟩ := Gammaℝ_eq_zero_iff.mp hg
    cases n with
    | zero => exact h0 (by simpa using hn)
    | succ k => exact hz.2 ⟨k, by simpa [neg_mul] using hn⟩
  have hl := hz.1
  rw [riemannZeta_def_of_ne_zero h0] at hl
  have hf : completedRiemannZeta z = 0 := (div_eq_zero_iff.mp hl).resolve_right hg
  refine ⟨lt_of_not_ge ?_, h1⟩
  intro hb
  have hop : 1 - z ≠ 0 := sub_ne_zero.mpr (by rintro rfl; simp at h1)
  apply riemannZeta_ne_zero_of_one_le_re (s:=1-z) (by simpa)
  rw [riemannZeta_def_of_ne_zero hop, completedRiemannZeta_one_sub, hf, zero_div]

/-- A direct proof of the first input in PropagatedIdentity. -/
theorem nonreal (z : ℂ) (hz : IsNontrivialZetaZero z) : z.im ≠ 0 := by
  intro he
  obtain ⟨hp, hl⟩ := in_strip hz
  have hm := re_nonneg hp he
  have hn : z ≠ 1 := by rintro rfl; simp at hl
  have h0 : z ≠ 0 := by rintro rfl; simp at hp
  have hf := hz.1
  rw [riemannZeta_eq_inv_sub_mul hn, product_formula hp] at hf
  have hb := (mul_eq_zero.mp ((mul_eq_zero.mp hf).resolve_left
    (inv_ne_zero (sub_ne_zero.mpr hn)))).resolve_left h0
  have ha := congrArg Complex.re hb
  simp only [sub_re, one_re, mul_re, sub_im, he, one_im, sub_self, zero_mul,
    sub_zero, zero_re] at ha
  nlinarith

/-- A weaker geometric condition. Both the choice of the successor and
    the size of the strict decrease may depend on the given zero. -/
def Descent : Prop :=
  ∀ z : ℂ, IsNontrivialZetaZero z → s4 z ≠ 0 →
    ∃ w : ℂ, IsNontrivialZetaZero w ∧ s0 w = s0 z ∧ 0 < |s4 w| ∧ |s4 w| < |s4 z|

def Forward : Prop :=
  ∀ z : ℂ, IsNontrivialZetaZero z →
    ∃ w : ℂ, IsNontrivialZetaZero w ∧ lambdaOf w = lambdaPrime z

def Fixed : Prop :=
  ∀ z : ℂ, IsNontrivialZetaZero z → lambdaPrime z = lambdaOf z

lemma fixed_forward (h : Fixed) : Forward :=
  fun z hz => ⟨z, hz, (h z hz).symm⟩

lemma forward_descent (h : Forward) : Descent := by
  intro z hz hn
  obtain ⟨w, hw, he⟩ := h z hz
  have ha : s4 w = gradeFourEigenvalue * s4 z := congrArg Complex.im he
  have hr := congrArg Complex.re he
  refine ⟨w, hw, hr, ?_, ?_⟩
  · rw [ha]
    exact abs_pos.mpr (mul_ne_zero gradeFourEigenvalue_pos.ne' hn)
  · rw [ha, abs_mul, abs_of_pos gradeFourEigenvalue_pos]
    exact mul_lt_of_lt_one_left (abs_pos.mpr hn) gradeFourEigenvalue_lt_one

private lemma norm_bdd (w : ℂ) : ‖w‖ ≤ |s0 w| + |s4 w| + 2 := by
  have hn := Complex.norm_le_abs_re_add_abs_im (lambdaOf w)
  change ‖lambdaOf w‖ ≤ |s0 w| + |s4 w| at hn
  by_cases hc : 2 ≤ ‖w‖
  · have hh : 1 ≤ ‖1 - w‖ := by
      have hh := norm_sub_norm_le w 1
      rw [norm_one, norm_sub_rev] at hh
      linarith
    have hl : ‖w‖ ≤ ‖lambdaOf w‖ := by
      rw [lambdaOf, norm_mul]
      exact le_mul_of_one_le_right (norm_nonneg w) hh
    linarith
  · linarith [abs_nonneg (s0 w), abs_nonneg (s4 w)]

/-- Take the smallest strictly positive discrepancy in a finite sublevel. -/
theorem descent_fixed (h : Descent) : Fixed := by
  intro z hz
  rw [lambdaPrime_eq_lambda_iff_s4_eq_zero]
  by_contra hn
  let S := {w : ℂ | IsNontrivialZetaZero w ∧ s0 w = s0 z ∧ 0 < |s4 w| ∧ |s4 w| ≤ |s4 z|}
  have hf : S.Finite := by
    refine (isCompact_closedBall (0 : ℂ)
      (|s0 z| + |s4 z| + 2)).inter_riemannZetaZeros_finite.subset ?_
    intro w hw
    refine ⟨?_, mem_riemannZetaZeros.mpr hw.1.1⟩
    rw [Metric.mem_closedBall, dist_zero_right]
    have hb := norm_bdd w
    rw [hw.2.1] at hb
    exact hb.trans (by linarith [hw.2.2.2])
  have hs : S.Nonempty := ⟨z, hz, rfl, abs_pos.mpr hn, le_rfl⟩
  classical
  have hne : hf.toFinset.Nonempty := by simpa using hs
  obtain ⟨w, hw0, hmin⟩ := hf.toFinset.exists_min_image (fun w => |s4 w|) hne
  have hw := hf.mem_toFinset.mp hw0
  obtain ⟨v, hv, he, hp, hl⟩ := h w hw.1 (abs_pos.mp hw.2.2.1)
  exact hl.not_ge (hmin v (hf.mem_toFinset.mpr ⟨hv, he.trans hw.2.1, hp, hl.le.trans hw.2.2.2⟩))

theorem cycle : Forward ↔ Fixed :=
  ⟨fun h => descent_fixed (forward_descent h), fixed_forward⟩

/-- The second input is equivalent to Mathlib’s exact statement of RH. -/
theorem fixed_iff_RH : Fixed ↔ RiemannHypothesis := by
  constructor
  · intro h z hz hn _
    exact (EchoCheck.sameQuestion nonreal).mp h z ⟨hz, hn⟩
  · intro h
    apply (EchoCheck.sameQuestion nonreal).mpr
    intro z hz
    exact h z hz.1 hz.2 (by rintro rfl; exact riemannZeta_one_ne_zero hz.1)

theorem forward_iff_RH : Forward ↔ RiemannHypothesis := cycle.trans fixed_iff_RH

theorem descent_iff_RH : Descent ↔ RiemannHypothesis :=
  ⟨fun h => fixed_iff_RH.mp (descent_fixed h), fun h => forward_descent (forward_iff_RH.mpr h)⟩

end EchoAudit
#print EchoAudit.Fixed
#print EchoAudit.Forward
#print EchoAudit.Descent
#check EchoAudit.nonreal
#check EchoAudit.fixed_iff_RH
#check EchoAudit.forward_iff_RH
#check EchoAudit.descent_iff_RH
#print axioms EchoAudit.nonreal
#print axioms EchoAudit.fixed_iff_RH
#print axioms EchoAudit.forward_iff_RH
#print axioms EchoAudit.descent_iff_RH

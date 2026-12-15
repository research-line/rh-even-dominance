import ResearchProofs.Projects.RhErh.Spec
import ResearchProofs.Projects.RhArtinProduct.Proof

/- Comparison of three ERH targets. No external ERH proof is imported.
   The 3-4-1 argument is based on Mathlib/NumberTheory/LSeries/Nonvanishing.lean.
   Copyright (c) 2024 Michael Stoll. Apache 2.0. Authors Michael Stoll, David Loeffler
   and Terence Tao. Adapted here for prime ideals, with limits over finite sets. -/

namespace ErhComparison
noncomputable section

open NumberField IsDedekindDomain Filter Topology
open Ideal

variable {K : Type} [Field K] [NumberField K]

/- Group by norms, including the zero ideal with zero coefficient. -/
def term (s : ℂ) (J : Ideal (𝓞 K)) : ℂ := (absNorm J : ℂ) ^ (-s)

lemma term_mul (s : ℂ) (J T : Ideal (𝓞 K)) :
    term s (J * T) = term s J * term s T := by
  simp only [term, map_mul, Nat.cast_mul]
  simpa only [Complex.ofReal_natCast] using
    Complex.mul_cpow_ofReal_nonneg (Nat.cast_nonneg (absNorm J))
      (Nat.cast_nonneg (absNorm T)) (-s)

lemma abs_sum (K : Type) [Field K] [NumberField K] {s : ℂ} (hs : 1 < s.re) :
    Summable (term (K := K) s) := by
  refine Summable.of_norm_bounded (ArtinProduct.sum_ideals K hs) fun J => ?_
  unfold term
  by_cases hn : absNorm J = 0
  · have hne : -s ≠ 0 := neg_ne_zero.mpr (by rintro rfl; norm_num at hs)
    rw [hn, Nat.cast_zero, Complex.zero_cpow hne, norm_zero]
    exact Real.rpow_nonneg (Nat.cast_nonneg _) _
  · rw [Complex.norm_natCast_cpow_of_pos (Nat.pos_of_ne_zero hn), Complex.neg_re]

lemma by_norm (K : Type) [Field K] [NumberField K] {s : ℂ} (hs : 1 < s.re) :
    (∑' J : Ideal (𝓞 K), term s J) = dedekindZeta K s := by
  rw [← ((abs_sum K hs).hasSum.tsum_fiberwise (fun J => absNorm J)).tsum_eq]
  unfold dedekindZeta LSeries
  refine tsum_congr fun n => ?_
  let T := {J : Ideal (𝓞 K) // absNorm J = n}
  change (∑' J : T, term s J.val) = _
  have he (J : T) : term s J.val = (n : ℂ) ^ (-s) := by
    unfold term
    rw [J.property]
  simp_rw [he, tsum_const, nsmul_eq_mul, LSeries.term_def]
  by_cases h : n = 0
  · have hn : -s ≠ 0 := neg_ne_zero.mpr (by rintro rfl; norm_num at hs)
    simp [h, Complex.zero_cpow hn]
  · simp only [ite_eq_right h, Complex.cpow_neg, div_eq_mul_inv]
    rfl


/- Sieve by a finite set of prime ideals. -/
open scoped Classical

def clean (T : Finset (HeightOneSpectrum (𝓞 K))) (J : Ideal (𝓞 K)) : Prop :=
  ∀ v ∈ T, ¬ J ≤ v.asIdeal

def rest (s : ℂ) (T : Finset (HeightOneSpectrum (𝓞 K))) (J : Ideal (𝓞 K)) : ℂ :=
  if clean T J then term s J else 0

lemma rest_sum {s : ℂ} (hs : 1 < s.re) (T : Finset (HeightOneSpectrum (𝓞 K))) :
    Summable (rest s T) := by
  refine Summable.of_norm_bounded (abs_sum K hs).norm fun J => ?_
  unfold rest
  split
  · exact le_rfl
  · simp

lemma away (T : Finset (HeightOneSpectrum (𝓞 K))) {v : HeightOneSpectrum (𝓞 K)}
    (hv : v ∉ T) (J : Ideal (𝓞 K)) : clean T (v.asIdeal * J) ↔ clean T J := by
  unfold clean
  refine forall_congr' fun w => forall_congr' fun hw => ?_
  have hd : ¬ v.asIdeal ≤ w.asIdeal := by
    intro he
    have e : v = w := HeightOneSpectrum.ext (v.isMaximal.eq_of_le w.isPrime.ne_top he)
    exact hv (e.symm ▸ hw)
  rw [w.isPrime.mul_le, or_iff_right hd]

lemma sieve_step (s : ℂ) (hs : 1 < s.re)
    (T : Finset (HeightOneSpectrum (𝓞 K))) {v : HeightOneSpectrum (𝓞 K)} (hv : v ∉ T) :
    (∑' J, rest s (insert v T) J) =
      (1 - term s v.asIdeal) * ∑' J, rest s T J := by
  let drop (J : Ideal (𝓞 K)) := if J ≤ v.asIdeal then rest s T J else 0
  have sm : Summable drop := by
    refine Summable.of_norm_bounded (rest_sum hs T).norm fun J => ?_
    unfold drop
    split
    · exact le_rfl
    · simp
  have inj : Function.Injective (fun J => v.asIdeal * J) :=
    mul_right_injective₀ v.prime.ne_zero
  have hdrop : (∑' J, drop J) = term s v.asIdeal * ∑' J, rest s T J := by
    have hr : Function.support drop ⊆ Set.range (fun J => v.asIdeal * J) := by
      intro J hJ
      have h : J ≤ v.asIdeal := by
        by_contra hn
        exact hJ (by simp [drop, hn])
      obtain ⟨U, hu⟩ := Ideal.dvd_iff_le.mpr h
      exact ⟨U, hu.symm⟩
    rw [← inj.tsum_eq hr, ← (rest_sum hs T).tsum_mul_left]
    refine tsum_congr fun J => ?_
    simp only [drop, Ideal.mul_le_left, ↓reduceIte, rest, away T hv, term_mul]
    split <;> simp
  have point (J : Ideal (𝓞 K)) : rest s (insert v T) J = rest s T J - drop J := by
    have c0 : clean (insert v T) J ↔ ¬ J ≤ v.asIdeal ∧ clean T J := by
      simp [clean]
    by_cases h : J ≤ v.asIdeal <;> simp [rest, drop, c0, h]
  simp_rw [point]
  rw [(rest_sum hs T).tsum_sub sm, hdrop, sub_mul, one_mul]


lemma sieve (K : Type) [Field K] [NumberField K] {s : ℂ} (hs : 1 < s.re)
    (T : Finset (HeightOneSpectrum (𝓞 K))) :
    (∑' J, rest s T J) = (∏ v ∈ T, (1 - term s v.asIdeal)) * dedekindZeta K s := by
  induction T using Finset.induction_on with
  | empty =>
    simpa [rest, clean] using by_norm K hs
  | @insert v T h ih =>
    rw [sieve_step s hs T h, ih, Finset.prod_insert h, mul_assoc]

lemma rest_limit (K : Type) [Field K] [NumberField K] {s : ℂ} (hs : 1 < s.re) :
    Tendsto (fun T : Finset (HeightOneSpectrum (𝓞 K)) => ∑' J, rest s T J)
      atTop (𝓝 1) := by
  let g (J : Ideal (𝓞 K)) : ℂ := if J = 1 then 1 else 0
  have one : (∑' J, g J) = 1 := by simp [g]
  rw [← one]
  refine tendsto_tsum_of_dominated_convergence (f := fun T J => rest s T J)
    (abs_sum K hs).norm (fun J => ?_) ?_
  · refine tendsto_const_nhds.congr' ?_
    by_cases ht : J = 1
    · have h (T : Finset (HeightOneSpectrum (𝓞 K))) : clean T (1 : Ideal (𝓞 K)) := by
        intro v _ h
        rw [Ideal.one_eq_top, top_le_iff] at h
        exact v.isPrime.ne_top h
      subst J
      exact Eventually.of_forall fun T => by
        simp only [rest, h T, g, ↓reduceIte]
        simp [term]
    by_cases hz : J = ⊥
    · have hn : -s ≠ 0 := neg_ne_zero.mpr (by rintro rfl; norm_num at hs)
      exact Eventually.of_forall fun T => by simp [g, rest, term, hz, Complex.zero_cpow hn]
    obtain ⟨P, hp, hP⟩ := Ideal.exists_le_maximal J (by simpa [Ideal.one_eq_top] using ht)
    let v : HeightOneSpectrum (𝓞 K) := ⟨P, hp.isPrime, fun h => hz (bot_unique (h ▸ hP))⟩
    filter_upwards [eventually_ge_atTop ({v} : Finset (HeightOneSpectrum (𝓞 K)))] with T hv
    have hc : ¬ clean T J := fun h => h v (hv (Finset.mem_singleton_self v)) hP
    simp only [g, ht, rest, hc, ↓reduceIte]
  · refine Eventually.of_forall fun T J => ?_
    unfold rest
    split
    · exact le_rfl
    · simp

lemma zeta_ne (K : Type) [Field K] [NumberField K] {s : ℂ} (hs : 1 < s.re) :
    dedekindZeta K s ≠ 0 := by
  intro h
  have lim := rest_limit K hs
  have same (T : Finset (HeightOneSpectrum (𝓞 K))) : (∑' J, rest s T J) = 0 := by
    rw [sieve K hs T, h, mul_zero]
  simp_rw [same] at lim
  exact zero_ne_one (tendsto_nhds_unique tendsto_const_nhds lim)

lemma prime_prod : PrimeProduct := by
  intro K _ _ s hs
  have hn := zeta_ne K hs
  have lim := (tendsto_const_nhds (x := dedekindZeta K s)).div (rest_limit K hs) one_ne_zero
  rw [div_one] at lim
  change Tendsto (fun T : Finset (HeightOneSpectrum (𝓞 K)) =>
    ∏ v ∈ T, (1 - term s v.asIdeal)⁻¹) atTop (𝓝 _)
  refine lim.congr' (Eventually.of_forall fun T => ?_)
  simp only [Pi.div_apply]
  rw [sieve K hs, Finset.prod_inv_distrib, div_eq_mul_inv, mul_inv, mul_left_comm, mul_inv_cancel₀ hn, mul_one]


/- The local 3-4-1 estimate. The key identity is a square on the unit circle. -/
open Complex

lemma log_estimate {a : ℝ} (ha : 0 ≤ a) (ha' : a < 1) {u : ℂ} (hu : ‖u‖ = 1) :
    0 ≤ 3 * (-log (1 - a)).re + 4 * (-log (1 - a * u)).re + (-log (1 - a * u ^ 2)).re := by
  have ha0 : ‖(a : ℂ)‖ < 1 := by rwa [Complex.norm_of_nonneg ha]
  have ha1 : ‖a * u‖ < 1 := by rwa [norm_mul, hu, mul_one]
  have ha2 : ‖a * u ^ 2‖ < 1 := by rwa [norm_mul, norm_pow, hu, one_pow, mul_one]
  have sum := (((Complex.hasSum_re (hasSum_taylorSeries_neg_log ha0)).mul_left 3).add
      ((Complex.hasSum_re (hasSum_taylorSeries_neg_log ha1)).mul_left 4)).add
      (Complex.hasSum_re (hasSum_taylorSeries_neg_log ha2))
  rw [← sum.tsum_eq]
  refine tsum_nonneg fun n => ?_
  simp only [← ofReal_pow, div_natCast_re, ofReal_re, mul_pow, mul_re, ofReal_im,
    zero_mul, sub_zero]
  rcases n.eq_zero_or_pos with rfl | hn
  · simp
  simp only [← mul_div_assoc, ← add_div]
  refine div_nonneg ?_ (Nat.cast_nonneg _)
  rw [← pow_mul, pow_mul', sq, mul_re, ← sq, ← sq, ← sq_norm_sub_sq_re, norm_pow, hu]
  convert (show 0 ≤ 2 * a ^ n * ((u ^ n).re + 1) ^ 2 by positivity) using 1
  ring

lemma norm_factor {z : ℂ} (hz : ‖z‖ < 1) :
    ‖(1 - z)⁻¹‖ = Real.exp (-log (1 - z)).re := by
  have hn : 1 - z ≠ 0 := sub_ne_zero.mpr fun h => by rw [← h, norm_one] at hz; exact lt_irrefl _ hz
  rw [← Complex.norm_exp, Complex.exp_neg, Complex.exp_log hn]

lemma circle {a : ℝ} (ha : 0 ≤ a) (ha' : a < 1) {u : ℂ} (hu : ‖u‖ = 1) :
    1 ≤ ‖((1 : ℂ) - a)⁻¹‖ ^ 3 * ‖(1 - a * u)⁻¹‖ ^ 4 * ‖(1 - a * u ^ 2)⁻¹‖ := by
  have ha0 : ‖(a : ℂ)‖ < 1 := by rwa [Complex.norm_of_nonneg ha]
  have ha1 : ‖a * u‖ < 1 := by rwa [norm_mul, hu, mul_one]
  have ha2 : ‖a * u ^ 2‖ < 1 := by rwa [norm_mul, norm_pow, hu, one_pow, mul_one]
  rw [norm_factor ha0, norm_factor ha1, norm_factor ha2, ← Real.exp_nat_mul,
    ← Real.exp_nat_mul, ← Real.exp_add, ← Real.exp_add]
  apply Real.one_le_exp_iff.mpr
  simpa only [Nat.cast_ofNat] using log_estimate ha ha' hu

def localNorm (s : ℂ) (v : HeightOneSpectrum (𝓞 K)) : ℝ :=
  ‖(1 - (absNorm v.asIdeal : ℂ) ^ (-s))⁻¹‖

lemma prime_341 (v : HeightOneSpectrum (𝓞 K)) {a : ℝ} (ha : 1 < a) (t : ℝ) :
    1 ≤ localNorm a v ^ 3 * localNorm (a + I * t) v ^ 4 * localNorm (a + 2 * I * t) v := by
  let n := absNorm v.asIdeal
  have hn : 2 ≤ n := ArtinProduct.norm_ge v
  have hp : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hc : (n : ℂ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
  have hlt : (n : ℝ) ^ (-a) < 1 := by
    rw [Real.rpow_neg hp.le, inv_lt_one_iff₀]
    exact .inr <| Real.one_lt_rpow (by exact_mod_cast (show 1 < n by omega)) (by linarith)
  have hphase : ‖(n : ℂ) ^ (-(I * t))‖ = 1 := by
    rw [Complex.norm_natCast_cpow_of_pos (by omega)]
    simp
  have est := circle (Real.rpow_nonneg hp.le (-a)) hlt hphase
  rw [ofReal_cpow hp.le, ofReal_neg, ofReal_natCast] at est
  unfold localNorm
  change 1 ≤ ‖(1 - (n : ℂ) ^ (-(a : ℂ)))⁻¹‖ ^ 3 *
    ‖(1 - (n : ℂ) ^ (-(a + I * t)))⁻¹‖ ^ 4 * ‖(1 - (n : ℂ) ^ (-(a + 2 * I * t)))⁻¹‖
  rw [neg_add, neg_add, cpow_add _ _ hc, cpow_add _ _ hc,
    show -(2 * I * (t : ℂ)) = ((2 : ℕ) : ℂ) * -(I * t) by norm_num; ring,
    cpow_nat_mul]
  exact est


lemma norm_limit (K : Type) [Field K] [NumberField K] {s : ℂ} (hs : 1 < s.re) :
    Tendsto (fun T : Finset (HeightOneSpectrum (𝓞 K)) => ∏ v ∈ T, localNorm s v)
      atTop (𝓝 ‖dedekindZeta K s‖) := by
  have full : Tendsto (fun T : Finset (HeightOneSpectrum (𝓞 K)) =>
      ∏ v ∈ T, (1 - (absNorm v.asIdeal : ℂ) ^ (-s))⁻¹) atTop (𝓝 (dedekindZeta K s)) :=
    prime_prod K s hs
  simpa only [norm_prod, localNorm] using full.norm

lemma global_341 (K : Type) [Field K] [NumberField K] {a : ℝ} (ha : 1 < a) (t : ℝ) :
    1 ≤ ‖dedekindZeta K a‖ ^ 3 * ‖dedekindZeta K (a + I * t)‖ ^ 4 *
      ‖dedekindZeta K (a + 2 * I * t)‖ := by
  have h0 : 1 < (a : ℂ).re := ha
  have h1 : 1 < ((a : ℂ) + I * t).re := by simpa using ha
  have h2 : 1 < ((a : ℂ) + 2 * I * t).re := by simpa using ha
  have lim := (((norm_limit K h0).pow 3).mul ((norm_limit K h1).pow 4)).mul (norm_limit K h2)
  apply ge_of_tendsto lim
  refine Eventually.of_forall fun T => ?_
  simp only [← Finset.prod_pow, ← Finset.prod_mul_distrib]
  exact Finset.prod_induction _ (fun x : ℝ => 1 ≤ x)
    (fun _ _ h h' => one_le_mul_of_one_le_of_one_le h h') le_rfl (fun v _ => prime_341 v ha t)


/- Remove the one simple pole and compare three horizontal translates. -/
variable (G : ℂ → ℂ)

lemma at_one (K : Type) [Field K] [NumberField K] (hG : Differentiable ℂ G)
    (he : ∀ s : ℂ, 1 < s.re → G s = (s - 1) * dedekindZeta K s) :
    G 1 = (dedekindZeta_residue K : ℂ) := by
  have hc : Continuous (fun x : ℝ => G x) := hG.continuous.comp continuous_ofReal
  have hlim : Tendsto (fun x : ℝ => G x) (𝓝[>] 1) (𝓝 (G 1)) := by
    simpa using (hc.tendsto 1).mono_left (nhdsWithin_le_nhds (s := Set.Ioi (1 : ℝ)))
  refine tendsto_nhds_unique hlim ((tendsto_sub_one_mul_dedekindZeta_nhdsGT K).congr' ?_)
  filter_upwards [self_mem_nhdsWithin] with x (hx : 1 < x)
  exact (he x hx).symm

lemma scaled_341 (K : Type) [Field K] [NumberField K]
    (he : ∀ s : ℂ, 1 < s.re → G s = (s - 1) * dedekindZeta K s)
    (t : ℝ) {x : ℝ} (hx : 0 < x) :
    ‖I * t + x‖ ^ 4 * ‖2 * I * t + x‖ ≤
    ‖(x : ℂ)‖ * ‖G (1 + x)‖ ^ 3 * ‖(x : ℂ)⁻¹ * G (1 + I * t + x)‖ ^ 4 *
    ‖G (1 + 2 * I * t + x)‖ := by
  have h0 : 1 < (1 + (x : ℂ)).re := by simpa using hx
  have h1 : 1 < (1 + I * t + x : ℂ).re := by simpa using hx
  have h2 : 1 < (1 + 2 * I * t + x : ℂ).re := by simpa using hx
  have X : ‖(x : ℂ)‖ ≠ 0 := norm_ne_zero_iff.mpr (Complex.ofReal_ne_zero.mpr hx.ne')
  have p := global_341 K (show 1 < 1 + x by linarith) t
  simp only [Complex.ofReal_add, Complex.ofReal_one] at p
  rw [show (1 + (x : ℂ) + I * t) = 1 + I * t + x by ring,
      show (1 + (x : ℂ) + 2 * I * t) = 1 + 2 * I * t + x by ring] at p
  apply le_trans (le_mul_of_one_le_right (by positivity) p)
  rw [he _ h0, he _ h1, he _ h2, add_sub_cancel_left,
      show 1 + I * (t : ℂ) + x - 1 = I * t + x by ring,
      show 1 + 2 * I * (t : ℂ) + x - 1 = 2 * I * t + x by ring]
  simp only [norm_mul, norm_inv]
  apply le_of_eq
  field_simp

lemma at_line (K : Type) [Field K] [NumberField K] (hG : Differentiable ℂ G)
    (he : ∀ s : ℂ, 1 < s.re → G s = (s - 1) * dedekindZeta K s)
    (t : ℝ) (ht : t ≠ 0) : G (1 + I * t) ≠ 0 := by
  intro hz
  have hx : Tendsto (fun x : ℝ => (x : ℂ)) (𝓝[>] 0) (𝓝 0) := by
    simpa using (continuous_ofReal.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi (0 : ℝ)))
  have hp : Tendsto (fun x : ℝ => (x : ℂ)) (𝓝[>] 0) (𝓝[≠] 0) := by
    apply tendsto_nhdsWithin_iff.mpr
    refine ⟨hx, ?_⟩
    filter_upwards [self_mem_nhdsWithin] with x (h : 0 < x)
    exact Complex.ofReal_ne_zero.mpr h.ne'
  have shift (z : ℂ) : Tendsto (fun x : ℝ => z + x) (𝓝[>] 0) (𝓝 z) := by
    simpa using hx.const_add z
  have val (z : ℂ) : Tendsto (fun x : ℝ => G (z + x)) (𝓝[>] 0) (𝓝 (G z)) :=
    (hG.continuous.tendsto z).comp (shift z)
  have der := ((hG (1 + I * t)).hasDerivAt.tendsto_slope_zero).comp hp
  simp only [hz, Function.comp_def, sub_zero, smul_eq_mul] at der
  have small := ((hx.norm.mul ((val 1).norm.pow 3)).mul (der.norm.pow 4)).mul
    (val (1 + 2 * I * t)).norm
  have lhs := ((shift (I * t)).norm.pow 4).mul (shift (2 * I * t)).norm
  have bad := le_of_tendsto_of_tendsto lhs small
    (show ∀ᶠ x in 𝓝[>] (0 : ℝ), _ from
      (eventually_mem_nhdsWithin).mono (fun x h => scaled_341 G K he t h))
  have hi : I * (t : ℂ) ≠ 0 := mul_ne_zero I_ne_zero (ofReal_ne_zero.mpr ht)
  have h2 : 2 * I * (t : ℂ) ≠ 0 :=
    mul_ne_zero (mul_ne_zero two_ne_zero I_ne_zero) (ofReal_ne_zero.mpr ht)
  simp only [norm_zero, zero_mul] at bad
  exact (not_le_of_gt (mul_pos (pow_pos (norm_pos_iff.mpr hi) 4) (norm_pos_iff.mpr h2))) bad

lemma closed_half : ClosedHalfPlane := by
  intro K _ _ G hG he
  have h := at_one G K hG he
  refine ⟨h, fun s hs => ?_⟩
  rcases hs.eq_or_lt with h' | h'
  · have eq : s = 1 + I * s.im := by
      conv_lhs => rw [← Complex.re_add_im s]
      rw [← h', ofReal_one, mul_comm]
    conv_lhs => rw [eq]
    by_cases h0 : s.im = 0
    · rw [h0, ofReal_zero, mul_zero, add_zero, h]
      exact ofReal_ne_zero.mpr (dedekindZeta_residue_ne_zero K)
    exact at_line G K hG he s.im h0
  · rw [he s h']
    exact mul_ne_zero (sub_ne_zero.mpr (by rintro rfl; norm_num at h')) (zeta_ne K h')


/- Uniqueness away from one and the comparison of the statements. -/
lemma unique_regularization (K : Type) [Field K] [NumberField K]
    (hG : Differentiable ℂ G)
    (he : ∀ s : ℂ, 1 < s.re → G s = (s - 1) * dedekindZeta K s)
    (Z : ℂ → ℂ) (hZ : PublicTest.IsDedekindZeta K Z) :
    Set.EqOn G (fun s => (s - 1) * Z s) ({1} : Set ℂ)ᶜ := by
  have hh : DifferentiableOn ℂ (fun s => (s - 1) * Z s) ({1} : Set ℂ)ᶜ :=
    (differentiableOn_id.sub_const 1).mul hZ.1
  refine AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq
    (hG.differentiableOn.analyticOnNhd isOpen_compl_singleton)
    (hh.analyticOnNhd isOpen_compl_singleton)
    (isConnected_compl_singleton_of_one_lt_rank (by rw [Complex.rank_real_complex]; norm_num)
      (1 : ℂ)).isPreconnected (z₀ := 2) (by norm_num) ?_
  have h : ∀ᶠ z : ℂ in 𝓝 2, 1 < z.re :=
    (isOpen_lt continuous_const Complex.continuous_re).mem_nhds (by norm_num)
  filter_upwards [h] with z hz
  rw [hZ.2 z hz, he z hz]

lemma internal_iff : ExtendedRiemannHypothesis.Statement ↔ Main384 := by
  constructor
  · intro H K _ _
    obtain ⟨g, hg, he, h⟩ := H K
    exact ⟨g, hg, (closed_half K g hg he).2 1 (by norm_num), he, fun s a _ => h s a⟩
  · intro H K _ _
    obtain ⟨g, hg, _, he, h⟩ := H K
    refine ⟨g, hg, he, fun s a hz => ?_⟩
    exact h s a (lt_of_not_ge (fun hs => (closed_half K g hg he).2 s hs hz)) hz

lemma public_iff : ExtendedRiemannHypothesis.Statement ↔ Continuation ∧ Strip := by
  constructor
  · intro H
    constructor
    · intro K _ _
      obtain ⟨g,hg,he,_⟩ := H K
      exact ⟨g,hg,he⟩
    intro K _ _ Z hZ s h₀ h₁ hs
    obtain ⟨g, hg, he, hz⟩ := H K
    have hn : s ≠ 1 := by rintro rfl; norm_num at h₁
    apply hz s h₀
    exact (unique_regularization g K hg he Z hZ hn).trans (by simp only [hs, mul_zero])
  · rintro ⟨exist, strip⟩ K _ _
    obtain ⟨g, hg, he⟩ := exist K
    let Z (z : ℂ) := g z / (z - 1)
    have hZ : PublicTest.IsDedekindZeta K Z := by
      constructor
      · exact hg.differentiableOn.div (differentiableOn_id.sub_const 1)
          (fun z hz => sub_ne_zero.mpr hz)
      intro z h
      have hn : z - 1 ≠ 0 := sub_ne_zero.mpr (by rintro rfl; norm_num at h)
      unfold Z
      rw [he z h, mul_div_cancel_left₀ _ hn]
    refine ⟨g, hg, he, fun s a hs => ?_⟩
    have hh : s.re < 1 := lt_of_not_ge fun h => (closed_half K g hg he).2 s h hs
    exact strip K Z hZ s a hh (by simp [Z, hs])

theorem bridge : Bridge :=
  ⟨prime_prod, closed_half, internal_iff, public_iff⟩

end
end ErhComparison

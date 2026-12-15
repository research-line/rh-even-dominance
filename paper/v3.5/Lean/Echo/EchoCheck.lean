import EchoRH

/- Read-only test of the statement behind the axiom in Tynski's EchoRH.
   Both inputs are named explicitly. No proof of RH is claimed. -/
namespace EchoCheck
open EchoRH

theorem sameQuestion
    (nonreal : ∀ z : ℂ, IsNontrivialZetaZero z → z.im ≠ 0) :
    (∀ z : ℂ, IsNontrivialZetaZero z → lambdaPrime z = lambdaOf z) ↔
    (∀ z : ℂ, IsNontrivialZetaZero z → z.re = 1 / 2) := by
  constructor
  · intro h z hz
    exact (pole_shift_trivial_iff_critical_line (nonreal z hz)).mp (h z hz)
  · intro h z hz
    exact (pole_shift_trivial_iff_critical_line (nonreal z hz)).mpr (h z hz)

end EchoCheck
#check EchoRH.IsNontrivialZetaZero
#check EchoRH.propagated_identity_residue_classical
#check EchoRH.nontrivialZero_im_ne_zero_classical
#check EchoRH.pole_shift_trivial_iff_critical_line
#check EchoRH.riemann_hypothesis
#check EchoCheck.sameQuestion
#print axioms EchoRH.riemann_hypothesis
#print axioms EchoCheck.sameQuestion
#print axioms EchoRH.tendsto_mul_logDerivZeta_simple_zero

import ResearchProofs.Projects.RhErh.Proof
import OAI.NumberTheory.ExtendedRiemannHypothesis.Main

/- A reference solution of the statement, with the difficult input due to
   OpenAI (openai/math, family 384). This does not identify a proof used
   by Levent Alpöge and his collaborator. The definition of Statement is
   imported verbatim in ResearchProofs.Projects.RhErh.Spec. -/
set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace ExtendedRiemannHypothesis

theorem statement : Statement :=
  ErhComparison.internal_iff.mpr
    OAI.NumberTheory.ExtendedRiemannHypothesis.dedekindZeta_criticalLine

end ExtendedRiemannHypothesis

#print ExtendedRiemannHypothesis.Statement
#check ExtendedRiemannHypothesis.statement
#print axioms ErhComparison.internal_iff
#print axioms OAI.NumberTheory.ExtendedRiemannHypothesis.dedekindZeta_criticalLine
#print axioms ExtendedRiemannHypothesis.statement

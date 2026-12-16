"""Pydantic schemas used by the research workflow and structured LLM outputs."""

from pydantic import BaseModel, Field


class ProjectProfile(BaseModel):
    research_title: str = ""
    research_problem: str = ""
    domain: str = ""
    motivation: str = ""
    objective: str = ""
    proposed_solution: str = ""
    methodology: str = ""
    dataset: str = ""
    dataset_size: str = ""
    input_output: str = ""
    algorithms_models: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    preprocessing: str = ""
    training_methodology: str = ""
    experimental_setup: str = ""
    evaluation_metrics: list[str] = Field(default_factory=list)
    actual_results: str = ""
    expected_contribution: str = ""
    limitations: str = ""
    hardware: str = ""
    software: str = ""
    deployment_details: str = ""
    confirmed_facts: list[str] = Field(default_factory=list)
    uncertain_facts: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    research_problem: str = ""
    research_objectives: list[str] = Field(default_factory=list)
    research_questions: list[str] = Field(default_factory=list)
    research_contributions: list[str] = Field(default_factory=list)
    methodology_approach: str = ""
    evaluation_strategy: str = ""
    literature_topics: list[str] = Field(default_factory=list)
    required_evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class LiteratureAnalysis(BaseModel):
    source_id: str = ""
    problem: str = "Not reported in the supplied abstract."
    methodology: str = "Not reported in the supplied abstract."
    dataset: str = "Not reported in the supplied abstract."
    models_or_algorithms: str = "Not reported in the supplied abstract."
    findings: str = "Not reported in the supplied abstract."
    limitations: str = "Not reported in the supplied abstract."
    relevance_to_project: str = ""


class LiteratureAnalysisReport(BaseModel):
    papers: list[LiteratureAnalysis] = Field(default_factory=list)


class LiteratureSynthesis(BaseModel):
    themes: list[str] = Field(default_factory=list)
    comparative_insights: list[str] = Field(default_factory=list)
    trends: list[str] = Field(default_factory=list)
    evidence_based_limitations: list[str] = Field(default_factory=list)
    writing_guidance: list[str] = Field(default_factory=list)


class ResearchGap(BaseModel):
    overall_gap: str = ""
    identified_gaps: list[str] = Field(default_factory=list)
    gap_evidence: list[str] = Field(default_factory=list)
    existing_approaches: list[str] = Field(default_factory=list)
    limitations_of_existing_work: list[str] = Field(default_factory=list)
    project_alignment: str = ""
    potential_contribution: str = ""
    confidence: str = ""


class OutlineSection(BaseModel):
    section_number: str = ""
    title: str
    purpose: str = ""
    key_points: list[str] = Field(default_factory=list)
    evidence_needed: list[str] = Field(default_factory=list)
    related_sources: list[str] = Field(default_factory=list)


class PaperOutline(BaseModel):
    title_candidates: list[str] = Field(default_factory=list)
    abstract_plan: str = ""
    research_problem: str = ""
    research_objectives: list[str] = Field(default_factory=list)
    research_gap: str = ""
    contribution_summary: list[str] = Field(default_factory=list)
    sections: list[OutlineSection] = Field(default_factory=list)
    writing_notes: list[str] = Field(default_factory=list)


class OutlineReview(BaseModel):
    decision: str = Field(description="approve or reject")
    timeliness_assessment: str = ""
    context_assessment: str = ""
    outline_assessment: str = ""
    feedback_for_planner: str = ""


class WrittenSection(BaseModel):
    section_title: str = ""
    content: str = ""
    claims: list[str] = Field(default_factory=list)
    citations_used: list[str] = Field(default_factory=list)
    citations_needed: list[str] = Field(default_factory=list)
    unsupported_or_missing: list[str] = Field(default_factory=list)
    index_terms: list[str] = Field(default_factory=list)  # only used for the Abstract


class FormulaDraft(BaseModel):
    subsection_title: str = ""
    left_hand_side: str = ""
    right_hand_side: str = ""
    where: str = ""
    evidence_quote: str = ""


class FormulaSet(BaseModel):
    formulas: list[FormulaDraft] = Field(default_factory=list)
    unsupported_or_missing: list[str] = Field(default_factory=list)


class CitationVerificationResult(BaseModel):
    citation_id: str = ""
    citation_text: str = ""
    cited_claim: str = ""
    source_title: str = ""
    source_authors: list[str] = Field(default_factory=list)
    source_year: str = ""
    source_doi: str = ""
    source_url: str = ""
    source_found: bool = False
    claim_supported: bool = False
    support_level: str = ""  # supported | partially_supported | unsupported | unclear
    evidence_from_source: str = ""
    issue: str = ""
    recommendation: str = ""
    section: str = ""


class CitationVerificationReport(BaseModel):
    overall_status: str = ""  # pass | needs_revision | insufficient_evidence
    total_citations: int = 0
    verified_citations: int = 0
    unsupported_citations: int = 0
    partial_citations: int = 0
    unclear_citations: int = 0
    missing_sources: int = 0
    results: list[CitationVerificationResult] = Field(default_factory=list)
    summary: str = ""
    critical_issues: list[str] = Field(default_factory=list)


class ClaimVerificationResult(BaseModel):
    claim_id: str = ""
    claim_text: str = ""
    section: str = ""
    claim_type: str = ""
    evidence_source: str = ""
    evidence_available: bool = False
    claim_supported: bool = False
    support_level: str = ""
    evidence_excerpt: str = ""
    issue: str = ""
    recommendation: str = ""


class ClaimVerificationReport(BaseModel):
    overall_status: str = ""
    total_claims: int = 0
    verified_claims: int = 0
    supported_claims: int = 0
    partial_claims: int = 0
    unsupported_claims: int = 0
    unclear_claims: int = 0
    results: list[ClaimVerificationResult] = Field(default_factory=list)
    summary: str = ""
    critical_issues: list[str] = Field(default_factory=list)


class ConsistencyVerificationResult(BaseModel):
    consistency_id: str = ""
    issue_type: str = ""
    sections_involved: list[str] = Field(default_factory=list)
    statement_a: str = ""
    statement_b: str = ""
    consistent: bool = True
    severity: str = ""  # low | medium | high | critical
    explanation: str = ""
    evidence: str = ""
    recommendation: str = ""


class ConsistencyVerificationReport(BaseModel):
    overall_status: str = ""
    total_checks: int = 0
    consistent_checks: int = 0
    inconsistent_checks: int = 0
    high_severity_issues: int = 0
    critical_issues: int = 0
    results: list[ConsistencyVerificationResult] = Field(default_factory=list)
    summary: str = ""
    critical_issues_list: list[str] = Field(default_factory=list)


class ReviewIssue(BaseModel):
    issue_id: str = ""
    issue_type: str = ""
    severity: str = ""
    section: str = ""
    description: str = ""
    evidence: str = ""
    recommendation: str = ""


class ReviewReport(BaseModel):
    overall_status: str = ""
    issues_found: bool = False
    total_issues: int = 0
    high_severity_issues: int = 0
    critical_issues: int = 0
    issues: list[ReviewIssue] = Field(default_factory=list)
    summary: str = ""
    revision_required: bool = False


class RevisionResult(BaseModel):
    section_title: str = ""
    revised_content: str = ""
    changes_made: list[str] = Field(default_factory=list)
    unresolved_issues: list[str] = Field(default_factory=list)


class FormattingResult(BaseModel):
    title: str = ""
    abstract: str = ""
    index_terms: list[str] = Field(default_factory=list)
    introduction: str = ""
    motivation: str = ""
    related_work: str = ""
    research_gaps: str = ""
    proposed_work: str = ""
    results_and_discussion: str = ""
    conclusion_and_future_work: str = ""
    formatting_notes: list[str] = Field(default_factory=list)


class FinalValidationResult(BaseModel):
    overall_status: str = ""  # pass | needs_revision | insufficient_evidence
    manuscript_present: bool = False
    citations_valid: bool = True
    claims_valid: bool = True
    consistency_valid: bool = True
    review_passed: bool = False
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    summary: str = ""


class EvaluationDimension(BaseModel):
    score: int = Field(ge=1, le=5)
    rationale: str = ""


class EquationEvaluation(BaseModel):
    equation: str = ""
    score: int = Field(ge=1, le=5)
    rationale: str = ""


class PaperEvaluationReport(BaseModel):
    overall_score: float = Field(ge=1, le=5)
    completeness: EvaluationDimension
    clarity: EvaluationDimension
    project_alignment: EvaluationDimension
    academic_structure: EvaluationDimension
    evidence_grounding: EvaluationDimension
    strengths: list[str] = Field(default_factory=list)
    improvement_areas: list[str] = Field(default_factory=list)
    equation_evaluations: list[EquationEvaluation] = Field(default_factory=list)
    summary: str = ""


__all__ = ['ProjectProfile', 'ResearchPlan', 'LiteratureAnalysis', 'LiteratureAnalysisReport', 'LiteratureSynthesis', 'ResearchGap', 'OutlineSection', 'PaperOutline', 'OutlineReview', 'WrittenSection', 'FormulaDraft', 'FormulaSet', 'CitationVerificationResult', 'CitationVerificationReport', 'ClaimVerificationResult', 'ClaimVerificationReport', 'ConsistencyVerificationResult', 'ConsistencyVerificationReport', 'ReviewIssue', 'ReviewReport', 'RevisionResult', 'FormattingResult', 'FinalValidationResult', 'EvaluationDimension', 'EquationEvaluation', 'PaperEvaluationReport']

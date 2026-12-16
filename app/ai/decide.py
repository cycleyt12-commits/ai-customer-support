from app.ai.agent import write_reply
from app.ai.classifier import classify
from app.ai.rules import CUSTOMER_STEPS, resolve_issue
from app.ai.schemas import Decision, PipelineResult


def run_pipeline(thread: str, has_attachments: bool = False) -> PipelineResult:
    """Run one thread and retain every structured model produced along the way."""
    classification = classify(thread)

    def escalate(reason: str, proposed_action: str | None = None) -> Decision:
        return Decision(
            action="escalate",
            section=classification.section,
            reply=classification.acknowledgement,
            reason=reason,
            proposed_action=proposed_action,
        )

    if has_attachments:
        return PipelineResult(
            classification=classification,
            decision=escalate("The email has attachments"),
        )
    if classification.needs_human:
        return PipelineResult(
            classification=classification,
            decision=escalate(classification.reason),
        )

    answer = write_reply(thread, classification.section)
    if answer.action == "escalate":
        decision = escalate(answer.reasoning)
    elif not answer.enough_information:
        decision = escalate("The knowledge base does not answer this")
    elif answer.issue:
        step = resolve_issue(answer.issue)
        if step not in CUSTOMER_STEPS:
            decision = escalate(f"Next step: {step}", proposed_action=step)
        elif answer.promises_an_action:
            decision = escalate("The reply promises an action")
        else:
            decision = Decision(
                action="reply",
                section=classification.section,
                reply=answer.reply,
                reason=answer.reasoning,
            )
    elif answer.promises_an_action:
        decision = escalate("The reply promises an action")
    else:
        decision = Decision(
            action="reply",
            section=classification.section,
            reply=answer.reply,
            reason=answer.reasoning,
        )

    return PipelineResult(
        classification=classification,
        agent_reply=answer,
        decision=decision,
    )


def decide(thread: str, has_attachments: bool = False) -> Decision:
    """Run the AI steps for one email thread and return the final decision."""
    return run_pipeline(thread, has_attachments).decision

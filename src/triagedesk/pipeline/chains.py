from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_openai import ChatOpenAI

from triagedesk.prompts.prompt_templates import (
    analysis_prompt,
    followup_prompt,
    mixed_prompt,
    negative_prompt,
    positive_prompt,
    safety_prompt,
    summary_prompt,
)
from triagedesk.prompts.schemas import ReviewAnalysis
from triagedesk.retrieval.retriever import format_docs, retriever, unique_sources

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
parser = StrOutputParser()

analysis_chain = analysis_prompt | model.with_structured_output(ReviewAnalysis)

summary_chain = summary_prompt | model | parser

parallel_chain = RunnableParallel(
    {
        "review": RunnableLambda(lambda x: x["review"]),
        "analysis": analysis_chain,
        "summary": summary_chain,
    }
)


def build_query(x):
    issues = x["analysis"].issues
    product = x["analysis"].product
    summary = x["summary"]
    if issues:
        return f"{product}: {', '.join(issues)}. {summary}"
    return "product review loyalty points"


retrieval_step = RunnableParallel(
    {"data": RunnablePassthrough(), "docs": RunnableLambda(build_query) | retriever}
)


def add_context(x):
    data = x["data"]
    review = data["review"]
    analysis = data["analysis"]
    summary = data["summary"]
    policy = format_docs(x["docs"])
    sources = unique_sources(x["docs"])
    return {
        "review": review,
        "analysis": analysis,
        "summary": summary,
        "policy": policy,
        "sources": sources,
    }


add_context_chain = RunnableLambda(add_context)

positive_chain = positive_prompt | model | parser
negative_chain = negative_prompt | model | parser
mixed_chain = mixed_prompt | model | parser
safety_chain = safety_prompt | model | parser

branch_chain = RunnableBranch(
    (lambda x: x["analysis"].sentiment == "positive", positive_chain),
    (lambda x: x["analysis"].sentiment == "negative", negative_chain),
    (lambda x: x["analysis"].sentiment == "mixed", mixed_chain),
    RunnableLambda(lambda x: "Could not classify the given review"),
)

output_chain = RunnableParallel({"data": RunnablePassthrough(), "reply": branch_chain})


def generate_report(x):

    review = x["data"]["review"]
    analysis = x["data"]["analysis"]
    policy = x["data"]["policy"]
    summary = x["data"]["summary"]
    sources = x["data"]["sources"]
    reply = x["reply"]

    product = analysis.product
    sentiment = analysis.sentiment
    urgency = analysis.urgency
    issues = analysis.issues

    reviewer = analysis.reviewer
    word_count = len(x["reply"].split())
    escalate = (sentiment == "negative") and (urgency == "high")

    return {
        "review": review,
        "product": product,
        "sentiment": sentiment,
        "urgency": urgency,
        "issues": issues,
        "reviewer": reviewer,
        "summary": summary,
        "policy": policy,
        "sources": sources,
        "reply": reply,
        "reply_word_count": word_count,
        "escalate": escalate,
    }


report_chain = RunnableLambda(generate_report)

final_chain = parallel_chain | retrieval_step | add_context_chain | output_chain | report_chain

build_followup_context = RunnableParallel(
    {
        "question": RunnableLambda(lambda x: x["question"]),
        "chat_history": RunnableLambda(lambda x: x["chat_history"]),
        "context": RunnableLambda(lambda x: x["product"] + " " + x["question"])
        | retriever
        | RunnableLambda(format_docs),
    }
)

followup_chain = build_followup_context | followup_prompt | model | parser

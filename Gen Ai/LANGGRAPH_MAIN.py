
from typing import TypedDict
from langgraph.graph import StateGraph, END


# =========================================================
# 1. STATE
# Shared data passed between all nodes
# =========================================================

class AgentState(TypedDict):
    query: str
    category: str
    documents: str
    validation_score: float
    retry_count: int
    response: str


# =========================================================
# 2. NODES
# Each node performs one operation
# =========================================================

# Router Node
def router(state: AgentState):

    print("Router Node")

    query = state["query"].lower()

    if "snowflake" in query:
        state["category"] = "snowflake"
    else:
        state["category"] = "general"

    return state


# Retrieval Node
def retrieve(state: AgentState):

    print("Retrieval Node")

    # In real project:
    # documents = vector_db.search(state["query"])

    state["documents"] = "Snowflake is a cloud data platform."

    return state


# Validation Node
def validate(state: AgentState):

    print("Validation Node")

    # Simulating validation score
    # In real project an LLM/reranker can calculate this.

    if state["retry_count"] == 0:
        state["validation_score"] = 0.60
    else:
        state["validation_score"] = 0.90

    return state


# Retry Node
def retry_retrieval(state: AgentState):

    print("Retry Node")

    state["retry_count"] += 1

    # Simulate better retrieval
    state["documents"] = (
        "Snowflake is a cloud-based data warehouse "
        "used for storing and analyzing data."
    )

    return state


# Generate Node
def generate(state: AgentState):

    print("Generate Node")

    state["response"] = (
        f"Question: {state['query']}\n"
        f"Answer based on documents: {state['documents']}"
    )

    return state


# General Response Node
def general_response(state: AgentState):

    print("General Response Node")

    state["response"] = "This is a general question."

    return state


# =========================================================
# 3. CONDITIONAL ROUTING FUNCTIONS
# =========================================================

# Decide where to go after Router
def route_query(state: AgentState):

    if state["category"] == "snowflake":
        return "retrieve"

    return "general"


# Decide where to go after Validation
def check_validation(state: AgentState):

    if state["validation_score"] >= 0.80:
        return "generate"

    # Prevent infinite retry
    if state["retry_count"] >= 2:
        return "generate"

    return "retry"


# =========================================================
# 4. CREATE GRAPH
# =========================================================

workflow = StateGraph(AgentState)


# =========================================================
# 5. ADD NODES
# =========================================================

workflow.add_node("router", router)

workflow.add_node("retrieve", retrieve)

workflow.add_node("validate", validate)

workflow.add_node("retry", retry_retrieval)

workflow.add_node("generate", generate)

workflow.add_node("general", general_response)


# =========================================================
# 6. ENTRY POINT
# =========================================================

workflow.set_entry_point("router")


# =========================================================
# 7. CONDITIONAL EDGE - ROUTER
# =========================================================

workflow.add_conditional_edges(
    "router",
    route_query,
    {
        "retrieve": "retrieve",
        "general": "general"
    }
)


# =========================================================
# 8. NORMAL EDGE
# =========================================================

workflow.add_edge(
    "retrieve",
    "validate"
)


# =========================================================
# 9. CONDITIONAL EDGE - VALIDATION
# =========================================================

workflow.add_conditional_edges(
    "validate",
    check_validation,
    {
        "generate": "generate",
        "retry": "retry"
    }
)


# =========================================================
# 10. LOOP
# Retry goes back to validation
# =========================================================

workflow.add_edge(
    "retry",
    "validate"
)


# =========================================================
# 11. END
# =========================================================

workflow.add_edge(
    "generate",
    END
)

workflow.add_edge(
    "general",
    END
)


# =========================================================
# 12. COMPILE
# =========================================================

app = workflow.compile()


# =========================================================
# 13. INVOKE
# =========================================================

result = app.invoke(
    {
        "query": "What is python?",
        "category": "",
        "documents": "",
        "validation_score": 0.0,
        "retry_count": 0,
        "response": ""
    }
)


# =========================================================
# 14. FINAL RESULT
# =========================================================

print("\nFinal Result:")
print(result["response"])

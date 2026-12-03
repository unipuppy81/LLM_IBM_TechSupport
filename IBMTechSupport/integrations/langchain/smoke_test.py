from importlib.metadata import version

from langchain_core.runnables import RunnableLambda


def add_one(value):
    return value + 1


def multiply_two(value):
    return value * 2


def main():
    chain = (RunnableLambda(add_one) | RunnableLambda(multiply_two))
    result = chain.invoke(10)
    assert result == 22

    print("LangChain Core:", version("langchain-core"))
    print("Chain Result:", result)
    print("LangChain Smoke Test: OK")


if __name__ == "__main__":
    main()
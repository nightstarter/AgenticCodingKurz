import ast
import json
import operator
import os
from typing import Any

from openai import OpenAI


client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY")
)

MODEL = os.environ.get("OPENAI_MODEL", "gpt-5")


# Povolené matematické operace.
# Nepoužíváme eval(), protože by umožnil spouštění libovolného Python kódu.
ALLOWED_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

ALLOWED_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> int | float:
    """
    Bezpečně vyhodnotí jednoduchý matematický výraz.

    Podporuje například:
        2 + 3
        10 / 4
        (15 + 7) * 3
        2 ** 8
    """

    if len(expression) > 200:
        raise ValueError("Výraz je příliš dlouhý.")

    tree = ast.parse(expression, mode="eval")

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("Logické hodnoty nejsou podporované.")

            if isinstance(node.value, (int, float)):
                return node.value

            raise ValueError("Je povoleno používat pouze čísla.")

        if isinstance(node, ast.BinOp):
            operator_type = type(node.op)

            if operator_type not in ALLOWED_BINARY_OPERATORS:
                raise ValueError("Tato matematická operace není povolená.")

            left = evaluate(node.left)
            right = evaluate(node.right)

            # Omezení proti absurdně náročným mocninám.
            if operator_type is ast.Pow and abs(right) > 100:
                raise ValueError("Exponent je příliš velký.")

            result = ALLOWED_BINARY_OPERATORS[operator_type](left, right)

            if abs(result) > 10**100:
                raise ValueError("Výsledek je příliš velký.")

            return result

        if isinstance(node, ast.UnaryOp):
            operator_type = type(node.op)

            if operator_type not in ALLOWED_UNARY_OPERATORS:
                raise ValueError("Tato unární operace není povolená.")

            return ALLOWED_UNARY_OPERATORS[operator_type](
                evaluate(node.operand)
            )

        raise ValueError(
            f"Nepovolená část výrazu: {type(node).__name__}"
        )

    return evaluate(tree)


TOOLS = [
    {
        "type": "function",
        "name": "calculate",
        "description": (
            "Vypočítá matematický výraz. Použij tento nástroj vždy, "
            "když odpověď vyžaduje přesný numerický výpočet."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "Matematický výraz, například "
                        "'(1250 * 1.21) + 450'."
                    ),
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        "strict": True,
    }
]


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """
    Směrovač lokálních nástrojů.
    Později sem lze přidat další funkce nebo volání externích API.
    """

    if name == "calculate":
        expression = arguments["expression"]
        result = safe_calculate(expression)

        return {
            "success": True,
            "expression": expression,
            "result": result,
        }

    return {
        "success": False,
        "error": f"Neznámý nástroj: {name}",
    }


def ask_llm(user_message: str) -> str:
    # První požadavek: uživatelský dotaz + seznam dostupných nástrojů.
    response = client.responses.create(
        model=MODEL,
        instructions=(
            "Jsi český asistent. "
            "Pro matematické výpočty používej nástroj calculate. "
            "Nevymýšlej si výsledek výpočtu sám."
        ),
        input=user_message,
        tools=TOOLS,
    )

    # Jeden response může obsahovat i více volání funkcí.
    tool_outputs = []

    for item in response.output:
        if item.type != "function_call":
            continue

        try:
            arguments = json.loads(item.arguments)
            tool_result = execute_tool(item.name, arguments)

        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            tool_result = {
                "success": False,
                "error": str(error),
            }

        print(
            f"LLM volá nástroj {item.name}: "
            f"{item.arguments}"
        )
        print(f"Výsledek nástroje: {tool_result}")

        tool_outputs.append(
            {
                "type": "function_call_output",
                "call_id": item.call_id,
                "output": json.dumps(
                    tool_result,
                    ensure_ascii=False,
                ),
            }
        )

    # Když model žádný nástroj nepotřeboval, vrátíme rovnou jeho text.
    if not tool_outputs:
        return response.output_text

    # Druhý požadavek: výsledek nástroje se vrátí modelu.
    final_response = client.responses.create(
        model=MODEL,
        previous_response_id=response.id,
        input=tool_outputs,
        tools=TOOLS,
    )

    return final_response.output_text


def main() -> None:
    question = input("Dotaz: ").strip()

    if not question:
        print("Nebyl zadán žádný dotaz.")
        return

    try:
        answer = ask_llm(question)
        print("\nOdpověď LLM:")
        print(answer)

    except Exception as error:
        print(f"\nChyba při komunikaci s API: {error}")


if __name__ == "__main__":
    main()
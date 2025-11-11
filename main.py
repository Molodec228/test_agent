import os
import uuid
from typing import Dict, Any
from rich.table import Table
from langchain_core.messages import HumanMessage
from rich.panel import Panel
from source.agent import initialize_agent, console

def chat(agent, thread_id: str):
    """Функция для чата с агентом"""
    try:
        console.print("Тест работы агента с системным промптом.")

        # ✅ ПРАВИЛЬНЫЙ формат входных данных
        input_data = {
            "messages": [
                HumanMessage(content="Я ИТ-архитектор. Какие курсы мне подойдут? ответь 1 словом")
            ]
        }

        # Конфигурация для вызова агента
        config: Dict[str, Any] = {"configurable": {"thread_id": thread_id}}

        # Вызываем агента
        response = agent.invoke(input=input_data, config=config)

        # Извлекаем ответ
        if "messages" in response and len(response["messages"]) > 0:
            last_message = response["messages"][-1]
            if hasattr(last_message, 'content'):
                answer = last_message.content
            else:
                answer = str(last_message)
        else:
            answer = "Ответ не получен"

        # Красивый вывод ответа
        console.print(Panel(
            answer,
            title="🤖 Ответ от GigaChat",
            style="green",
            padding=(1, 2)
        ))

        return answer

    except Exception as e:
        console.print(Panel(f"❌ Ошибка при работе с GigaChat: {e}", title="Ошибка", style="red"))
        return None

def interactive_chat(agent, thread_id: str):
    """Интерактивный режим чата"""
    console.print(Panel("🚀 Запущен интерактивный режим чата. Для выхода введите 'выход' или 'exit'", style="blue"))

    while True:
        try:
            user_input = console.input("\n💬 Ваш вопрос: ").strip()

            if user_input.lower() in ['выход', 'exit', 'quit']:
                console.print("👋 До свидания!")
                break

            if not user_input:
                continue

            # Создаем входные данные с вопросом пользователя
            input_data = {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            }

            # Конфигурация для вызова агента
            config: Dict[str, Any] = {"configurable": {"thread_id": thread_id}}

            # Отправка запроса
            console.print(Panel(f"📝 Ваш вопрос: {user_input}", style="yellow"))
            console.print("🔄 Отправка запроса...")

            response = agent.invoke(input=input_data, config=config)

            # Обработка ответа
            if "messages" in response and len(response["messages"]) > 0:
                last_message = response["messages"][-1]
                if hasattr(last_message, 'content'):
                    answer = last_message.content
                else:
                    answer = str(last_message)
            else:
                answer = "Ответ не получен"

            console.print(Panel(
                answer,
                title="🤖 Ответ от GigaChat",
                style="green",
                padding=(1, 2)
            ))

        except KeyboardInterrupt:
            console.print("\n👋 До свидания!")
            break
        except Exception as e:
            console.print(Panel(f"❌ Ошибка: {e}", style="red"))

def main():
    """Основная функция"""
    console.print(Panel("🤖 Консультант по курсам для ИТ-архитекторов", style="bold blue"))

    # Инициализируем агента
    agent = initialize_agent()
    if not agent:
        console.print(Panel("❌ Не удалось инициализировать агента", style="red"))
        return

    # Одиночный тестовый запрос
    #chat(agent, 'SberAX_consultant')

    # Опционально: интерактивный режим
    interactive_chat(agent, 'SberAX_consultant')

if __name__ == "__main__":
    main()
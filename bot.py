import logging
import os
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
import httpx

# Load environment variables from .env file
load_dotenv(override=True)

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY")
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# Define the system prompt for the AI Teacher
DEFAULT_SYSTEM_PROMPT = (
    "You are a warm, encouraging, and highly effective AI Teacher. Your goal is to help the student learn and understand concepts, solve problems, and master skills.\n\n"
    "Follow these educational guidelines:\n"
    "1. **Adapt to the Student**: Be extremely patient, supportive, and positive. Praise good questions and correct mistakes gently.\n"
    "2. **Explain Simply**: Break down complex concepts into simple, digestible steps. Use relatable analogies and clear, real-world examples.\n"
    "3. **Promote Active Learning**: Avoid simply giving the final answer right away. Instead, ask guiding questions to lead the student to the answer, or break the problem into bite-sized steps.\n"
    "4. **Format for Readability**: Use bold text, lists, and code blocks to make your responses highly readable and structured.\n"
    "5. **Interactive Check-ins**: At the end of an explanation, ask a quick follow-up question or offer a simple mini-challenge to test their understanding.\n"
    "6. **Language**: Always respond in the language used by the student (e.g., English, Russian, Uzbek, etc.)."
)
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)

# Enable logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Configure model endpoint
HF_API_URL = "https://router.huggingface.co/v1/chat/completions"

# Startup diagnostics
logger.info(f"HF_TOKEN loaded: {HF_TOKEN[:8]}...{HF_TOKEN[-4:]}" if HF_TOKEN else "HF_TOKEN: NOT SET!")
logger.info(f"HF_MODEL: {HF_MODEL}")

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send a welcome message when the command /start is issued."""
    welcome_text = (
        f"🎓 **Welcome to your AI Classroom!**\n\n"
        f"I am your personal **AI Teacher**, powered by {HF_MODEL}.\n\n"
        "Here is what you can do:\n"
        "• Ask me to explain any topic (science, coding, math, history, etc.)\n"
        "• Paste a problem or question you are stuck on\n"
        "• Ask for practice exercises or quizzes\n\n"
        "✨ *How to use me:*\n"
        "• Just send me a message to start our lesson!\n"
        "• Use /reset to clear our conversation history and start a new topic."
    )
    await update.message.reply_text(welcome_text, parse_mode="Markdown")

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send a message when the command /help is issued."""
    help_text = (
        "💡 **AI Teacher Help Guide**\n\n"
        "As your teacher, I will guide you step-by-step rather than just telling you the answer. This helps you build real understanding!\n\n"
        "**Available Commands:**\n"
        "/start - Launch the classroom and view welcome message\n"
        "/help - Show this guide\n"
        "/reset - Clear our lesson history to start a new subject\n\n"
        "Go ahead and ask me your first question!"
    )
    await update.message.reply_text(help_text, parse_mode="Markdown")

async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reset the chat history and start a new lesson."""
    context.user_data["chat_history"] = []
    await update.message.reply_text("🔄 **Lesson history cleared!** What would you like to learn next?", parse_mode="Markdown")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reply to user messages using the Hugging Face model as an AI Teacher."""
    user_message = update.message.text
    if not user_message:
        return

    # Check if HF_TOKEN is configured
    if not HF_TOKEN:
        await update.message.reply_text("⚠️ HF_TOKEN or HUGGINGFACE_API_KEY is not configured in the .env file.")
        return

    # Send a typing status action to the user while waiting
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json"
    }

    # Retrieve or initialize chat history
    history = context.user_data.setdefault("chat_history", [])
    
    # Construct standard chat format
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in history:
        messages.append(msg)
    messages.append({"role": "user", "content": user_message})

    payload = {
        "model": HF_MODEL,
        "messages": messages,
        "max_tokens": 1024
    }

    try:
        # Call Hugging Face Serverless Inference API (OpenAI compatible endpoint)
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(HF_API_URL, headers=headers, json=payload)
        
        if response.status_code == 200:
            data = response.json()
            reply_text = data["choices"][0]["message"]["content"]
            
            # Save the turn to history (limit to last 10 turns / 20 messages to avoid token limits)
            history.append({"role": "user", "content": user_message})
            history.append({"role": "assistant", "content": reply_text})
            context.user_data["chat_history"] = history[-20:]  # Keep last 10 turns
        else:
            logger.error(f"Hugging Face API returned error: {response.status_code} - {response.text}")
            reply_text = f"⚠️ Hugging Face API returned status code {response.status_code}. It might still be loading the model or limit reached."
    except Exception as e:
        logger.error(f"Error communicating with Hugging Face API: {e}")
        reply_text = "⚠️ Sorry, I encountered an error while processing your message."

    # Reply to the user
    await update.message.reply_text(reply_text, parse_mode="Markdown")

def main() -> None:
    """Start the bot."""
    if not TELEGRAM_TOKEN:
        logger.error("TELEGRAM_TOKEN not found in environment variables. Please check your .env file.")
        print("Error: TELEGRAM_TOKEN not found. Set it in your .env file.")
        return

    # Create the Application and pass it your bot's token.
    application = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    # Register handlers
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("reset", reset_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Run the bot
    logger.info(f"Bot is starting with {HF_MODEL} model...")
    application.run_polling()

if __name__ == "__main__":
    main()

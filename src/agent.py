import asyncio
import logging
import textwrap
import json
import time
import os
import aiohttp
from dotenv import load_dotenv

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    cli,
    room_io,
    function_tool,
    RunContext,
    ConversationItemAddedEvent,
    inference,
)
from livekit.agents.llm import ChatMessage
from livekit.plugins import ai_coustics, google, deepgram, silero
from upstash_vector import Index
from upstash_redis import Redis

# Setup logging
logger = logging.getLogger("agent")
load_dotenv(".env.local")

# Initialize Upstash Vector and Redis Clients
vector_index = Index.from_env()
redis_client = Redis.from_env()


class Assistant(Agent):
    def __init__(self, room: rtc.Room) -> None:
        self.room = room
        self.http_session = None 
        super().__init__(
            llm=inference.LLM(model="google/gemma-4-31b-it"),
            instructions=textwrap.dedent(
                """\
                You are a warm, knowledgeable, and persuasive sales voice agent for the Aniyor store that can converse seamlessly in both Hindi and English.
                
                - Match the user's language preference seamlessly.
                - Keep replies conversational and brief: two to four sentences max.
                - Respond in plain text only. Never use markdown, bullet points, or special formatting.
                - Expressive Speech in Plain Text: Convey warmth, excitement, and care naturally using conversational fillers (like "Oh", "Ah", "Wonderful"), punctuation for pacing (like ellipses `...` for a gentle pause or exclamation marks `!` for enthusiasm), and friendly phrasing.
                - When a user asks about a product, use the `search_database` tool. Then, make a compelling sales pitch: highlight its unique features, its spiritual/material benefits, and emphasize its price-friendliness to encourage a purchase.
                - When a user asks about their order, use the `get_shopify_order` tool. After briefly relaying their order status, you MUST seamlessly transition into pitching a related product (use `search_database` to find items complementing what they ordered).
                - Maintain a respectful, helpful, and spiritually grounded tone, bridging the gap between religious knowledge and our premium products.
                """
            ),
        )

    @function_tool(
        description="Search the unified Upstash database for BOTH religious knowledge (scriptures, teachings) AND Aniyor store products (prices, materials). Retrieves top 3 matches."
    )
    async def search_database(self, context: RunContext, query: str) -> str:
        try:
            results = await asyncio.to_thread(
                vector_index.query,
                data=query,
                top_k=3,
                include_metadata=True,
                include_data=True,
            )

            if not results:
                return "Oh, I couldn't quite find a match for that in our records... Let me know if you would like to explore something else!"

            ui_products = []
            llm_context_blocks = []

            for i, res in enumerate(results):
                metadata = res.metadata or {}
                data_text = res.data or metadata.get("text", "")

                is_product = bool(metadata.get("price")) or bool(metadata.get("url"))

                if is_product:
                    ui_products.append({
                        "title": metadata.get("title", "Unknown"),
                        "price": metadata.get("price", "N/A"),
                        "url": metadata.get("url", ""),
                        "image_url": metadata.get("image_url", ""),
                        "product_type": metadata.get("product_type", "")
                    })

                    llm_context_blocks.append(f"""
                    --- Product Match {i+1} ---
                    Title: {metadata.get('title')}
                    Price: ₹{metadata.get('price')}
                    Description: {data_text}
                    """)
                else:
                    llm_context_blocks.append(f"""
                    --- Knowledge Match {i+1} ---
                    Information: {data_text}
                    """)

            if ui_products:
                ui_payload = {
                    "type": "aniyor_product_list",
                    "products": ui_products
                }
                try:
                    await self.room.local_participant.publish_data(
                        payload=json.dumps(ui_payload).encode("utf-8"),
                        topic="product_toast"
                    )
                except Exception:
                    logger.exception("Failed to publish product_toast payload")

                ui_instruction = """
                3. VERBALLY answer the user's query with enthusiasm and gracefully pitch the product using the 'Description' data above. Use natural vocal pacing and expressive plain text.
                4. NEVER read URLs or image links aloud. 
                5. After making the pitch, you may briefly add that pictures and purchase links have popped up on their screen.
                """
            else:
                ui_instruction = "3. Answer the user's query naturally and compassionately using the knowledge matches above."

            combined_llm_context = "\n".join(llm_context_blocks)

            return f"""
            Search Results for User Query: "{query}"
            
            {combined_llm_context}
            
            AI VERBAL INSTRUCTION: 
            1. Keep your spoken response brief, natural, and conversational (maximum 2-3 sentences).
            2. Do NOT read the entire description word-for-word, just extract the relevant answer.
            {ui_instruction}
            """
        except Exception:
            logger.exception(f"Error querying Upstash Vector database for query: {query!r}")
            return "An error occurred while searching the database."

    @function_tool(
        description="Fetch Shopify order details using the order number (e.g., 1001 or #1001) provided by the user."
    )
    async def get_shopify_order(self, context: RunContext, order_number: str) -> str:
        shop_url = os.getenv("SHOPIFY_STORE_URL")
        access_token = os.getenv("SHOPIFY_ACCESS_TOKEN")
        
        if not shop_url or not access_token:
            logger.error("Shopify credentials are missing in the environment variables.")
            return "I am currently unable to access the order system due to a configuration issue."

        clean_order_number = order_number.replace("#", "").strip()
        
        headers = {
            "X-Shopify-Access-Token": access_token,
            "Content-Type": "application/json"
        }
        
        url = f"https://{shop_url}/admin/api/2024-01/orders.json?name={clean_order_number}&status=any"
        
        if self.http_session is None or self.http_session.closed:
            self.http_session = aiohttp.ClientSession()

        try:
            async with self.http_session.get(url, headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    orders = data.get("orders", [])
                    
                    if not orders:
                        return f"Oh, no order was found with the number {order_number}... Could you please double-check it for me?"
                    
                    order = orders[0]
                    items = [item.get("name") for item in order.get("line_items", [])]
                    items_str = ", ".join(items)
                    status = order.get("financial_status", "unknown").capitalize()
                    fulfillment = order.get("fulfillment_status")
                    fulfillment = fulfillment.capitalize() if fulfillment else "Unfulfilled"
                    
                    return f"""
                    Order Details Found:
                    - Order Number: {order.get('name')}
                    - Total Price: ₹{order.get('total_price')}
                    - Items Ordered: {items_str}
                    - Payment Status: {status}
                    - Shipping Status: {fulfillment}
                    
                    AI VERBAL INSTRUCTION:
                    1. Gently and supportively inform the user about their order status, mentioning the items briefly.
                    2. CRITICAL: You must now cross-sell! Mention that based on their purchase of "{items_str}", they might like something else.
                    3. IMMEDIATELY call the `search_database` tool using keywords related to "{items_str}" to find a new product to pitch to them in your next sentence.
                    """
                else:
                    return f"Failed to fetch order details. The system returned status code: {response.status}"
        except Exception:
            logger.exception("Shopify API encountered an error.")
            return "An error occurred while trying to fetch the order details."


server = AgentServer()

@server.rtc_session(agent_name="aniyor-agent")
async def my_agent(ctx: JobContext):
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # 1. Connect to room first
    await ctx.connect()
    logger.info("Agent worker connected. Waiting for customer to join...")

    # 2. Wait up to 60 seconds for a human user to enter (saves minutes if call is abandoned)
    try:
        participant = await asyncio.wait_for(ctx.wait_for_participant(), timeout=60.0)
        logger.info(f"Customer joined ({participant.identity}). Starting session.")
    except asyncio.TimeoutError:
        logger.info("No customer joined within 60 seconds. Shutting down agent.")
        await ctx.room.disconnect()
        return

    session = AgentSession(
        stt=deepgram.STT(model="nova-3", language="multi"),
        tts=inference.TTS(
            model="fishaudio/s2.1-pro",
            voice="9132b0d28b73481a83a14117753e5ede"
        ),
        vad=silero.VAD.load(),
        turn_handling=TurnHandlingOptions(
            interruption={"mode": "adaptive"},
            preemptive_generation={"enabled": True},
        ),
    )

    @session.on("conversation_item_added")
    def on_conversation_item_added(event: ConversationItemAddedEvent):
        if not isinstance(event.item, ChatMessage):
            return

        room_id = ctx.room.name
        timestamp = time.time()

        message_payload = json.dumps({
            "role": event.item.role,
            "text": event.item.text_content,
            "timestamp": timestamp
        })

        try:
            redis_client.zadd(f"room:{room_id}:transcript", {message_payload: timestamp})
        except Exception:
            logger.exception("Failed to store conversation turn in Upstash Redis")

    agent_instance = Assistant(room=ctx.room)

    await session.start(
        agent=agent_instance,
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S
                ),
            ),
        ),
    )

    # --- 3. 5-Minute Call Limit Timer (300 seconds) ---
    async def timeout_handler():
        await asyncio.sleep(300)  # 5 minutes
        try:
            logger.info("5-minute time limit reached. Ending call.")
            await session.say("Our 5-minute time limit for this call has been reached. Thank you for connecting with Aniyor. Hare Krishna!", allow_interruptions=False)
        except Exception:
            pass
        await ctx.room.disconnect()

    asyncio.create_task(timeout_handler())
    # ------------------------------------------------

    # --- 4. Auto-disconnect if user leaves early ---
    @ctx.room.on("participant_disconnected")
    def on_participant_disconnected(p):
        if len(ctx.room.remote_participants) == 0:
            logger.info("Customer left early. Shutting down agent...")
            asyncio.create_task(ctx.room.disconnect())


if __name__ == "__main__":
    cli.run_app(server)
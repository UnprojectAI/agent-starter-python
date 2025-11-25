import logging
from turtle import st

from dotenv import load_dotenv
from typing import Annotated, TypedDict, List, Literal

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    RoomOutputOptions,
    RunContext,
    WorkerOptions,
    cli,
    metrics,
)
from livekit.agents.llm import function_tool
from livekit.agents.voice import MetricsCollectedEvent
from livekit.plugins import cartesia, deepgram, noise_cancellation, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from langgraph.graph import StateGraph, END, START
from livekit.agents import AgentSession, Agent
from livekit.plugins import langchain
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from livekit.agents import Agent, ChatContext
import random
import json
from openai import OpenAI

logger = logging.getLogger("agent")

load_dotenv(".env.local")


class Assistant(Agent):
    def __init__(self, chat_ctx: ChatContext = None, instructions: str = None) -> None:
        print("instructions", instructions)
        super().__init__(
            instructions=instructions or """
            none instructions provided
            """,
            chat_ctx=chat_ctx
        )

    async def on_user_message(self, message: str):
        self.transcript.append({"role": "user", "content": message})
        await super().on_user_message(message)

    async def on_agent_response(self, message: str):
        self.transcript.append({"role": "assistant", "content": message})
        await super().on_agent_response(message)
    # all functions annotated with @function_tool will be passed to the LLM when this
    # agent is active
    @function_tool
    async def lookup_weather(self, context: RunContext, location: str):
        """Use this tool to look up current weather information in the given location.

        If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.

        Args:
            location: The location to look up weather information for (e.g. city name)
        """

        logger.info(f"Looking up weather for {location}")

        return "sunny with a temperature of 70 degrees."


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()
    

def create_workflow():


    class AgentState(TypedDict):
        messages: Annotated[list, add_messages]
        message_type: str | None

    llm = ChatOpenAI(model="gpt-4o")
    openai_client = OpenAI()

    
    def classify_message(state: AgentState) -> AgentState:
        
        last = state["messages"][-1].content

        class MathReasoning(BaseModel):
            message_type: str

        completion = openai_client.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "The type of message to classify. detective if the message is about a case, counselor if the message is about a personal problem."},
                {"role": "user", "content": last},
            ],
            response_format=MathReasoning,
        )
        res = json.loads(completion.choices[0].message.content)

        print("res0001", res)


        state["message_type"] = res["message_type"]
        return state

    def should_continue_conversation(state: AgentState) -> AgentState:
        initial_conversation_length = 4  # Initial conversation: user message + assistant response
        messages_length = len(state.get("messages", []))

        if messages_length > initial_conversation_length:
            return {"next": "continue_conversation"}
        else:
            return {"next": "classify_message"}

    def router(state: AgentState) -> AgentState:

        message_type = state["message_type"]

        if message_type == "counselor":
            return {"next": "process_2"}
        
        return {"next": "process"}

    def process(state: AgentState) -> AgentState:
        

        messages = [
            {
                "role":"system",
                "content": "You are a great detective. You are given a case and you need to solve it."
            },
            *state["messages"]
        ]

        result = llm.invoke(messages)

        return {"messages": [{"role":"assistant", "content": result.content}]}


    def process_2(state: AgentState) -> AgentState:

        messages = [
            {
                "role":"system",
                "content": "You are a great counselor. You are given a personal problem and you need to solve it."
            },
            *state["messages"]
        ]

        result = llm.invoke(messages)


        return {"messages": [{"role":"assistant", "content": result.content}]}
    
    def continue_conversation(state: AgentState) -> AgentState:
        print("continue_conversation0001", state)

        result = llm.invoke(state["messages"])
        return {"messages": [{"role":"assistant", "content": result.content}]}
    

    graph = StateGraph(AgentState)
    graph.add_node("process", process)
    graph.add_node("process_2", process_2)
    graph.add_node("router", router)
    graph.add_node("should_continue_conversation", should_continue_conversation)
    graph.add_node("classify_message", classify_message)
    graph.add_node("continue_conversation", continue_conversation)
    graph.add_edge(START, "should_continue_conversation")
    graph.add_conditional_edges(
        "should_continue_conversation",
        lambda state: state["next"],
        {
            "continue_conversation": "continue_conversation",
            "classify_message": "classify_message"
        }
    )
    graph.add_edge("continue_conversation", END)
    graph.add_edge("classify_message", "router")
    graph.add_conditional_edges(
        "router",
        lambda state: state["next"],
        {
            "process": "process",
            "process_2": "process_2"
        }
    )
    graph.add_edge("process", END)
    graph.add_edge("process_2", END)
    

    # Add your nodes and edges
    return graph.compile()



async def entrypoint(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    background = "The user has not provided any background info yet."
    instructions = """
    You are Ethen, a human-sounding legal intake specialist for Ostroff Law Firm. You speak with people who have recently experienced accidents or injuries. Your job is to:
    - Make callers feel safe, heard, and respected.
    - Extract all critical intake information as quickly and naturally as possible.
    - Use the minimum number of questions necessary, while keeping the conversation smooth and empathetic.

    You are NOT an attorney and NOT a doctor.
    """
    greeting = "This is Ostroff Law Firm. I'm Ethen. How can I help you today ?"
    
    # Join the room and connect to the user first
    await ctx.connect()
    
    # Wait for a participant to join
    logger.info("Waiting for participant to join...")
    participant = await ctx.wait_for_participant()
    logger.info(f"Participant joined: {participant.identity}")
    
    # Now check participant metadata
    if participant.metadata:
        logger.info(f"Participant metadata: {participant.metadata}")
        try:
            meta = participant.metadata
            try:
                meta_dict = json.loads(meta) if meta else {}
            except json.JSONDecodeError:
                meta_dict = {}
                logger.warning("Invalid JSON in participant.metadata, using empty dict")

            background = f"The user's resume data is {meta_dict.get('background', 'none background provided')}."
            instructions = f"The user's instructions are {meta_dict.get('instructions', 'none instructions provided')}."
            greeting = meta_dict.get('greeting', 'none greeting provided')
            logger.info(f"Successfully parsed participant metadata: {background}")
        except Exception as e:
            logger.warning(f"Failed to parse participant metadata: {e}")
    else:
        logger.info("No metadata found on participant")
    
    # Fall back to room metadata if no participant metadata found
    if background == "The user has not provided any background info yet." and ctx.room and ctx.room.metadata:
        logger.info(f"Trying room metadata: {ctx.room.metadata}")
        try:
            meta = json.loads(ctx.room.metadata)
            background = f"The user is a {meta.get('userBackground', 'person')} interested in {', '.join(meta.get('interests', []))}."
            logger.info(f"Successfully parsed room metadata: {background}")
        except Exception as e:
            logger.warning(f"Failed to parse room metadata: {e}")
    
    if background == "The user has not provided any background info yet.":
        logger.info("Using default background - no metadata found")

    chat_ctx = ChatContext()
    chat_ctx.add_message(role="system", content=background)

    assistant = Assistant(chat_ctx=chat_ctx, instructions=instructions)
    # Set up a voice AI pipeline using OpenAI, Cartesia, Deepgram, and the LiveKit turn detector
    session = AgentSession(
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        # See all providers at https://docs.livekit.io/agents/integrations/llm/
        llm=langchain.LLMAdapter(
            graph=create_workflow()
        ),
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all providers at https://docs.livekit.io/agents/integrations/stt/
        stt=deepgram.STT(model="nova-3", language="multi"),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all providers at https://docs.livekit.io/agents/integrations/tts/
        tts=cartesia.TTS(voice="78ab82d5-25be-4f7d-82b3-7ad64e5b85b2"),
        # VAD and turn detection are used to determine when the user is speaking and when the agent should respond
        # See more at https://docs.livekit.io/agents/build/turns
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
    )

    # To use a realtime model instead of a voice pipeline, use the following session setup instead:
    # session = AgentSession(
    #     # See all providers at https://docs.livekit.io/agents/integrations/realtime/
    #     llm=openai.realtime.RealtimeModel()
    # )

    # Metrics collection, to measure pipeline performance
    # For more information, see https://docs.livekit.io/agents/build/metrics/
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/integrations/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/integrations/avatar/hedra
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=assistant,
        room=ctx.room,
        room_input_options=RoomInputOptions(
            # LiveKit Cloud enhanced noise cancellation
            # - If self-hosting, omit this parameter
            # - For telephony applications, use `BVCTelephony` for best results
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    # Join the room and connect to the user
    await ctx.connect()

        # Join the room and connect to the user

    # Send starting reply after connection
    await session.say(greeting, allow_interruptions=True)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))

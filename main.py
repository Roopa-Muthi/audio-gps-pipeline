import asyncio
from app.orchestrator import PipelineOrchestrator


async def main():
    orchestrator = PipelineOrchestrator()
    await orchestrator.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")

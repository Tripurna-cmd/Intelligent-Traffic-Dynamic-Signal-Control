
from simulation.sumo_manager import SumoManager


def main():

    print("=" * 65)
    print("TRAFFIC SIGNAL CONFIGURATION INSPECTION")
    print("=" * 65)

    manager = SumoManager(
        use_gui=False,
        step_length=1.0
    )

    try:

        manager.start()

        conn = manager._conn()
        tl_id = manager.tl_id

        print("\nTraffic Light ID:", tl_id)

        print("\nAVAILABLE ROAD EDGES")
        print("-" * 65)

        for edge in conn.edge.getIDList():
            if not edge.startswith(":"):
                print(edge)

        print("\nCONTROLLED SIGNAL LINKS")
        print("-" * 65)

        links = conn.trafficlight.getControlledLinks(tl_id)

        for index, connections in enumerate(links):

            for connection in connections:

                incoming, outgoing, via = connection

                print(
                    f"Link {index}: "
                    f"{incoming} -> {outgoing}"
                )

        print("\nTRAFFIC SIGNAL PROGRAMS")
        print("-" * 65)

        programs = conn.trafficlight.getAllProgramLogics(tl_id)

        for program in programs:

            print("\nProgram ID:", program.programID)

            for index, phase in enumerate(program.phases):

                print(
                    f"Phase {index} | "
                    f"Duration: {phase.duration}s | "
                    f"State: {phase.state}"
                )

        print("\nCURRENT SIGNAL")
        print(manager.get_signal_state())

        print("\n" + "=" * 65)
        print("SIGNAL INSPECTION COMPLETED")
        print("=" * 65)

    finally:

        manager.close()


if __name__ == "__main__":
    main()

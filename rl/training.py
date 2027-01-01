from rl.policy_agent import PolicyAgent
from rl.self_play import train_game


def run_training(num_games=10, max_plies=256):
    if num_games < 1:
        raise ValueError("num_games must be at least 1.")

    agents = {
        "A": PolicyAgent(),
        "B": PolicyAgent(),
    }

    updates = {"A": 0, "B": 0}
    games = []

    for game_number in range(1, num_games + 1):
        if game_number % 2 == 1:
            white_name, black_name = "A", "B"
        else:
            white_name, black_name = "B", "A"

        result = train_game(
            white_agent=agents[white_name],
            black_agent=agents[black_name],
            max_plies=max_plies,
        )

        if result["losses"]["white"] is not None:
            updates[white_name] += 1

        if result["losses"]["black"] is not None:
            updates[black_name] += 1

        games.append({
            "game": game_number,
            "white": white_name,
            "black": black_name,
            "plies": result["plies"],
            "reason": result["reason"],
            "rewards": result["rewards"],
            "losses": result["losses"],
        })

        print(
            f"Game {game_number}: {result['reason']} "
            f"| Updates A/B: {updates['A']}/{updates['B']}"
        )

    return {
        "agents": agents,
        "games": games,
        "updates": updates,
    }


if __name__ == "__main__":
    run_training()
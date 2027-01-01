from pathlib import Path
from copy import deepcopy
from rl.policy_agent import PolicyAgent
from rl.self_play import train_game
from rl.run_records import create_run_folder, append_event, save_summary


def tournament_points(result):
    if not result["terminated"]:
        return {"white": 0.0, "black": 0.0}
    
    if result["winner"] == "WHITE WINS!":
        return {"white": 1.0, "black": 0.0}
    if result["winner"] == "BLACK WINS!":
        return {"white": 0.0, "black": 1.0}

    return {"white": 0.5, "black": 0.5}

def run_training(
        num_games=1000,
        max_plies=256,
        target_score=100,
        source_run=None,
        on_progress=None,
    ):
    if num_games < 1:
        raise ValueError("num_games must be at least 1.")
    if target_score <= 0:
        raise ValueError("target_score must be greater than zero.")
    if max_plies < 1:
        raise ValueError("max_plies must be at least 1.")

    agents = {
        "A": PolicyAgent(),
        "B": PolicyAgent(),
    }

    source_folder = None

    if source_run is not None:
        source_folder = Path(source_run).resolve()

        for name, agent in agents.items():
            agent.load(source_folder / f"agent_{name}.pt")

    settings = {
        "num_games": num_games,
        "max_plies": max_plies,
        "target_score": target_score,
        "source_run": (
            str(source_folder)
            if source_folder is not None
            else None
        ),
    }

    run_folder = create_run_folder(settings)
    print("Saving run to:", run_folder)

    def report(event):
        append_event(run_folder, event)

        if on_progress is not None:
            on_progress(deepcopy(event))

    for name, agent in agents.items():
        agent.save(run_folder / f"agent_{name}.pt")

    updates = {"A": 0, "B": 0}
    scores = {"A": 0.0, "B": 0.0}
    
    games = []
    stop_reason = "game_limit"

    report({
        "event": "run_start",
        "scores": scores.copy(),
        "settings": settings,
    })

    for game_number in range(1, num_games + 1):
        if game_number % 2 == 1:
            white_name, black_name = "A", "B"
        else:
            white_name, black_name = "B", "A"

        def record_game_start(snapshot):
            next_player = snapshot["next_player"]

            if next_player == "white":
                next_agent = white_name
            else:
                next_agent = black_name

            report({
                "event": "game_start",
                "game": game_number,
                "ply": 0,
                "white": white_name,
                "black": black_name,
                "board": snapshot["board"],
                "next_player": next_player,
                "next_agent": next_agent,
                "scores": scores.copy(),
                "updates": updates.copy(),
            })

        def record_move(decision, ply):
            player = decision["player"]

            if player == "white":
                agent_name = white_name
            else:
                agent_name = black_name

            next_player = decision["next_player"]

            if next_player == "white":
                next_agent = white_name
            elif next_player == "black":
                next_agent = black_name
            else:
                next_agent = None

            report({
                "event": "move",
                "game": game_number,
                "ply": ply,
                "white": white_name,
                "black": black_name,
                "agent": agent_name,
                "player": player,
                "board_before": decision["board_before"],
                "board_after": decision["board_after"],
                "action": decision["action"],
                "next_player": next_player,
                "next_agent": next_agent,
                "game_over": decision["game_over"],
                "scores": scores.copy(),
            })

        result = train_game(
            white_agent=agents[white_name],
            black_agent=agents[black_name],
            max_plies=max_plies,
            on_move=record_move,
            on_game_start=record_game_start,
        )

        scores_before = scores.copy()
        points = tournament_points(result)

        points_by_agent = {
            white_name: points["white"],
            black_name: points["black"],
        }

        for name, earned_points in points_by_agent.items():
            scores[name] += earned_points

        if result["losses"]["white"] is not None:
            updates[white_name] += 1

        if result["losses"]["black"] is not None:
            updates[black_name] += 1

        games.append({
            "game": game_number,
            "white": white_name,
            "black": black_name,
            "plies": result["plies"],
            "terminated": result["terminated"],
            "truncated": result["truncated"],
            "reason": result["reason"],
            "winner": result["winner"],
            "rewards": result["rewards"],
            "losses": result["losses"],
            "points": points_by_agent,
            "scores_before": scores_before,
            "scores": scores.copy(),
        })

        game_event = games[-1].copy()
        game_event["event"] = "game_end"
        game_event["updates"] = updates.copy()

        report(game_event)

        for name, agent in agents.items():
            agent.save(run_folder / f"agent_{name}.pt")

        print(
            f"Game {game_number}: {result['reason']} "
            f"| Scores A/B: {scores['A']}/{scores['B']} "
            f"| Updates A/B: {updates['A']}/{updates['B']}"
        )

        if max(scores.values()) >= target_score:
            stop_reason = "target_reached"
            break

    summary = {
        "games_played": len(games),
        "scores": scores.copy(),
        "updates": updates.copy(),
        "stop_reason": stop_reason,
        "target_score": target_score,
    }

    save_summary(run_folder, summary)

    report({
        "event": "run_end",
        "summary": summary,
    })

    return {
        "agents": agents,
        "games": games,
        "updates": updates,
        "scores": scores,
        "stop_reason": stop_reason,
        "target_score": target_score,
        "run_folder": str(run_folder),
    }


if __name__ == "__main__":
    run = run_training()

    print("Run ended:", run["stop_reason"])
    print("Games played:", len(run["games"]))
    print("Final scores:", run["scores"])
    print("Learning updates:", run["updates"])
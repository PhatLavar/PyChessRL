from rl.rl_environment import ChessEnvironment
from rl.policy_agent import PolicyAgent
from rl.encoding import encode_observation


def play_game(
    white_agent,
    black_agent,
    max_plies=256,
    on_move=None,
    on_game_start=None,
):
    if max_plies < 1:
        raise ValueError("max_plies must be at least 1.")

    env = ChessEnvironment()
    plies = 0
    trajectory = []

    if on_game_start is not None:
        snapshot = {
            "board": tuple(
                tuple(row)
                for row in env.game_state.board.board
            ),
            "next_player": (
                "white"
                if env.game_state.white_to_move
                else "black"
            ),
        }

        on_game_start(snapshot)

    while not env.game_state.game_over and plies < max_plies:
        if env.game_state.white_to_move:
            agent = white_agent
            player = "white"
        else:
            agent = black_agent
            player = "black"

        observation = encode_observation(env.game_state)
        legal_actions = env.legal_actions()
        action = agent.choose_action(observation, legal_actions)

        board_before = tuple(
            tuple(row)
            for row in env.game_state.board.board
        )

        origin, target, promotion = action
        env.step(origin, target, promotion)

        board_after = tuple(
            tuple(row)
            for row in env.game_state.board.board
        )

        if env.game_state.game_over:
            next_player = None
        elif env.game_state.white_to_move:
            next_player = "white"
        else:
            next_player = "black"
        
        decision = {
            "player": player,
            "observation": observation,
            "board_before": board_before,
            "board_after": board_after,
            "legal_actions": legal_actions,
            "action": action,
            "next_player": next_player,
            "game_over": env.game_state.game_over,
        }

        trajectory.append(decision)
        plies += 1

        if on_move is not None:
            on_move(decision, plies)

    return {
        "plies": plies,
        "terminated": env.game_state.game_over,
        "truncated": not env.game_state.game_over,
        "reason": env.game_state.game_result or "move_limit",
        "winner": env.game_state.winner,
        "rewards": env.terminal_rewards(),
        "trajectory": trajectory,
    }

def train_game(
    white_agent,
    black_agent,
    max_plies=256,
    on_move=None,
    on_game_start=None,
):
    if white_agent is black_agent:
        raise ValueError("Use two separate agents for training.")

    result = play_game(
        white_agent,
        black_agent,
        max_plies=max_plies,
        on_move=on_move,
        on_game_start=on_game_start,
    )
    result["losses"] = {
        "white": None,
        "black": None,
    }

    if not result["terminated"]:
        return result

    agents = {
        "white": white_agent,
        "black": black_agent,
    }

    for player, agent in agents.items():
        decisions = [
            decision
            for decision in result["trajectory"]
            if decision["player"] == player
        ]

        reward = result["rewards"][player]

        result["losses"][player] = agent.learn(
            decisions,
            reward,
        )

    return result

if __name__ == "__main__":
    agent_a = PolicyAgent()
    agent_b = PolicyAgent()

    result = train_game(agent_a, agent_b)

    print("Plies:", result["plies"])
    print("Reason:", result["reason"])
    print("Winner:", result["winner"])
    print("Rewards:", result["rewards"])
    print("Losses:", result["losses"])
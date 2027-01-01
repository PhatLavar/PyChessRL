from rl.rl_environment import ChessEnvironment
from rl.policy_agent import PolicyAgent
from rl.encoding import encode_observation


def play_game(white_agent, black_agent, max_plies=256):
    if max_plies < 1:
        raise ValueError("max_plies must be at least 1.")

    env = ChessEnvironment()
    plies = 0
    trajectory = []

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
        
        decision = {
            "player": player,
            "observation": observation,
            "board_before": board_before,
            "legal_actions": legal_actions,
            "action": action,
        }

        trajectory.append(decision)
        plies += 1

    return {
        "plies": plies,
        "terminated": env.game_state.game_over,
        "truncated": not env.game_state.game_over,
        "reason": env.game_state.game_result or "move_limit",
        "winner": env.game_state.winner,
        "rewards": env.terminal_rewards(),
        "trajectory": trajectory,
    }

if __name__ == "__main__":
    agent_a = PolicyAgent()
    agent_b = PolicyAgent()

    result = play_game(agent_a, agent_b)

    print("Plies:", result["plies"])
    print("Reason:", result["reason"])
    print("Winner:", result["winner"])
"""Serve the original JAX π0.5 LIBERO policy on a loopback-only websocket."""

import argparse
import logging

from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    policy = policy_config.create_trained_policy(config.get_config("pi05_libero"), args.checkpoint)
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="127.0.0.1", port=args.port, metadata=policy.metadata,
    ).serve_forever()


if __name__ == "__main__":
    main()

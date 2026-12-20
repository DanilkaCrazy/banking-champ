# Image of the agent. The platform does not build or run agents: you run this image yourself.
#
#   docker build -t my-agent .
#   docker run -p 127.0.0.1:8000:8090 my-agent
#
# Follow the connector instructions in the README and use http://127.0.0.1:8000/a2a
# on the host. No public address is needed. For the
# public-address way set AGENT_PUBLIC_URL to the endpoint you register: the agent card announces
# it, and it must match. Without it the card URL is derived from the Host header of the request.
FROM python:3.12-slim

WORKDIR /app
# The framework has no dependencies; the model client does. Keep this in sync with
# pyproject.toml so the Docker image can run the same agent as `uv run`.
COPY pyproject.toml .
RUN pip install --no-cache-dir "openai>=1.40"
COPY a2a_agent/ a2a_agent/
COPY my_agent.py .
COPY banking_agent.py .

ENV PYTHONUNBUFFERED=1
EXPOSE 8090
CMD ["python", "-m", "a2a_agent", "--agent", "banking_agent:BankingAgent", "--port", "8090"]

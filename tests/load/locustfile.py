"""Locust load test for the Grounded Hinglish Bhagavad Gita QA API."""

from __future__ import annotations

import random

from locust import HttpUser, TaskSet, between, task

GITA_QUESTIONS = [
    "BG 2.47 ka matlab kya hai aur fal ki chinta kiye bina karm kaise kare?",
    "Chanchal mann ko shant aur control kaise kare?",
    "Aatma amar hai isse maut ka darr kaise door hota hai?",
    "Gussa aur krodh ko shant karne ke liye Gita kya kehti hai?",
    "Bhakti aur sharanagati se jeevan mein santosh kaise milta hai?",
    "What does the Bhagavad Gita teach about equanimity in success and failure?",
]

OOD_QUESTIONS = [
    "What is the boiling point of liquid nitrogen?",
    "How do I configure Kubernetes horizontal pod autoscaling?",
]


class GitaQATaskSet(TaskSet):
    """Mixed load: 65% single ask, 15% batch ask, 10% retrieve, 10% health."""

    @task(65)
    def single_ask(self):
        q = random.choice(GITA_QUESTIONS + OOD_QUESTIONS)
        with self.client.post(
            "/api/v1/ask",
            json={"question": q, "top_k": 4, "language": "hinglish"},
            name="/api/v1/ask",
            catch_response=True,
        ) as res:
            if res.status_code == 200 and "answer" in res.json():
                res.success()
            elif res.status_code == 503:
                res.failure("Engine not ready (503)")
            else:
                res.failure(f"Unexpected status: {res.status_code}")

    @task(15)
    def batch_ask(self):
        qs = random.sample(GITA_QUESTIONS, k=3)
        with self.client.post(
            "/api/v1/ask/batch",
            json={"questions": qs, "top_k": 3, "language": "hinglish"},
            name="/api/v1/ask/batch",
            catch_response=True,
        ) as res:
            if res.status_code == 200 and res.json().get("count") == 3:
                res.success()
            else:
                res.failure(f"Unexpected batch response: {res.status_code}")

    @task(10)
    def retrieve_only(self):
        q = random.choice(GITA_QUESTIONS)
        self.client.post("/api/v1/retrieve", json={"query": q, "top_k": 4}, name="/api/v1/retrieve")

    @task(10)
    def health(self):
        self.client.get("/health/live", name="/health/live")


class GitaQAUser(HttpUser):
    tasks = [GitaQATaskSet]
    wait_time = between(0.5, 2.0)

# Social-Media-Analysis-ML-model-
A production-hardened NLP pipeline for Saudi social media intent classification. Features dialect-aware scrubbing, SHA-256 integrity verification, and an active-learning BI layer for real-time consumer insights.

Saudi Social Media Intent Intelligence Engine
A comprehensive, production-grade NLP suite designed to transform raw Saudi dialect social media data into actionable business intelligence. This engine is architected for high-integrity environments, handling the nuances of Saudi Arabic morphology, sarcasm, and consumer behavior.

🚀 Key Features
Intelligence Core (v2.2): A hardened inference singleton utilizing calibrated Logistic Regression and ensemble-based de-noising to achieve high-precision intent classification across multiple labels (Complaint, Inquiry, Praise, Sarcasm).

Dialect-Aware Scrubbing: Custom v3.0 preprocessing pipeline featuring context-aware character squashing for Arabic script, stable emoji fingerprinting (order-insensitive), and fuzzy deduplication.

Enterprise-Grade Security: * SHA-256 Trust Anchor: Strict-require bootstrap process to prevent model tampering.

Data Privacy: Dual-write architecture with automatic PII masking (Saudi ID, mobile numbers, and emails) at the database layer.

Storage & Performance: High-concurrency SQLite implementation with Write-Ahead Logging (WAL) and BEGIN IMMEDIATE transaction handling.

Executive BI Dashboard: A Streamlit-based analytical layer providing sunburst visualizations, trend analysis, and a Human-in-the-Loop (HITL) interface

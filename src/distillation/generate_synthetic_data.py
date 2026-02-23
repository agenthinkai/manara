#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
Manara-3B | Step 1: Data Distillation Pipeline
==============================================================================
Role     : Senior AI Researcher & FinTech Engineer
Project  : Manara-3B — Sovereign SLM for Kuwaiti Banking Sector
Author   : Manus AI
Version  : 1.0.0
==============================================================================

This script uses the Jais API (via an OpenAI-compatible interface) as the
"Teacher" model to generate 50,000 high-fidelity, bilingual (Business Arabic /
English) synthetic instruction-response pairs for fine-tuning Manara-3B.

Domain Coverage:
  1. Kuwaiti Banking Regulations (CBK 2026)
  2. Sharia-Compliant Financial Logic (Murabaha / Wakala / Ijara / Mudarabah)
  3. Boursa Kuwait Reporting Standards (ESG, Disclosure, Corporate Governance)

Usage:
  python generate_synthetic_data.py \
      --output_dir ../../data/processed \
      --num_pairs 50000 \
      --batch_size 10 \
      --model jais-13b-chat \
      --lang bilingual

Dependencies:
  pip install openai tqdm pyyaml
==============================================================================
"""

import os
import json
import time
import random
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from openai import OpenAI
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("../../logs/distillation.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Domain Taxonomy
# ---------------------------------------------------------------------------
# Each domain is defined with a set of topic seeds in both Arabic and English.
# The generator will sample from these seeds to produce diverse prompts.

DOMAIN_TAXONOMY = {
    "cbk_regulations": {
        "weight": 0.40,  # 40% of total pairs
        "description": "Central Bank of Kuwait (CBK) 2026 regulatory framework",
        "topic_seeds_ar": [
            "متطلبات نسبة كفاية رأس المال وفق تعليمات بنك الكويت المركزي 2026",
            "قواعد مكافحة غسل الأموال وتمويل الإرهاب في القطاع المصرفي الكويتي",
            "إطار الرقابة الاحترازية الكلية والحد الأدنى لمتطلبات السيولة",
            "تعليمات بنك الكويت المركزي بشأن الإقراض الاستهلاكي والتجزئة",
            "ضوابط الحوكمة المؤسسية وإدارة المخاطر في البنوك الكويتية",
            "متطلبات الإفصاح والشفافية وفق المعيار الدولي IFRS 9",
            "إطار الأمن السيبراني والمرونة التشغيلية الصادر عن بنك الكويت المركزي 2025",
            "نظام تسوية المدفوعات الكويتي KACH وضوابط التحويلات الإلكترونية",
            "نظام إدارة النزاعات KDMS وآليات حماية المستهلك المصرفي",
            "متطلبات رأس المال الرقابي وفق اتفاقية بازل 3 المطبقة في الكويت",
            "قواعد الإطار المفتوح للخدمات المصرفية Open Banking في الكويت",
            "ضوابط تأسيس البنوك وفتح الفروع داخل وخارج الكويت",
        ],
        "topic_seeds_en": [
            "CBK 2026 capital adequacy ratio requirements for Kuwaiti banks",
            "Anti-money laundering and counter-terrorism financing rules in Kuwait",
            "Macroprudential supervision framework and liquidity coverage ratio",
            "CBK consumer lending and retail banking guidelines",
            "Corporate governance and risk management requirements for Kuwaiti banks",
            "IFRS 9 disclosure and transparency requirements in Kuwait",
            "CBK cybersecurity and operational resilience framework 2025",
            "Kuwait Automated Clearing House (KACH) payment settlement rules",
            "Kuwait Dispute Management System (KDMS) and consumer protection",
            "Basel III capital requirements as implemented by the CBK",
            "CBK Open Banking regulatory framework and API standards",
            "Rules for establishing banks and opening branches in Kuwait",
        ],
    },
    "sharia_finance": {
        "weight": 0.35,  # 35% of total pairs
        "description": "Sharia-compliant financial instruments and Islamic banking logic",
        "topic_seeds_ar": [
            "هيكل عقد المرابحة في التمويل الإسلامي وشروط صحته الشرعية",
            "عقد الوكالة بالاستثمار وتطبيقاته في البنوك الإسلامية الكويتية",
            "عقد الإجارة المنتهية بالتمليك وأحكامه في التمويل العقاري الإسلامي",
            "عقد المضاربة وتوزيع الأرباح والخسائر في الصناديق الاستثمارية",
            "عقد المشاركة المتناقصة في تمويل المشاريع والشركات",
            "صكوك الاستثمار الإسلامية وهياكل الإصدار المتوافقة مع الشريعة",
            "ضوابط الرقابة الشرعية في البنوك الإسلامية الكويتية",
            "محاسبة المعاملات الإسلامية وفق معايير AAOIFI",
            "أحكام الزكاة على الودائع والاستثمارات المصرفية",
            "عقد السلم والاستصناع في تمويل القطاع الزراعي والصناعي",
            "ضوابط الاستثمار في الأسهم الشرعية وقوائم الأسهم المتوافقة",
            "التحوط الإسلامي وأدوات إدارة المخاطر المتوافقة مع الشريعة",
        ],
        "topic_seeds_en": [
            "Murabaha contract structure in Islamic finance and its Sharia validity conditions",
            "Wakala investment agency contract and its applications in Kuwaiti Islamic banks",
            "Ijara Muntahia Bittamleek (lease-to-own) and its rules in Islamic real estate finance",
            "Mudarabah profit-sharing contract and loss distribution in investment funds",
            "Diminishing Musharakah contract in project and corporate finance",
            "Islamic Sukuk structures and Sharia-compliant issuance frameworks",
            "Sharia supervisory board governance in Kuwaiti Islamic banks",
            "Accounting for Islamic transactions under AAOIFI standards",
            "Zakat calculation on bank deposits and investment accounts",
            "Salam and Istisna contracts in agricultural and industrial finance",
            "Sharia-compliant equity screening and stock lists",
            "Islamic hedging instruments and Sharia-compliant risk management tools",
        ],
    },
    "boursa_kuwait": {
        "weight": 0.25,  # 25% of total pairs
        "description": "Boursa Kuwait reporting, disclosure, and corporate governance standards",
        "topic_seeds_ar": [
            "متطلبات الإفصاح المالي الدوري للشركات المدرجة في بورصة الكويت",
            "دليل إعداد تقارير الاستدامة ESG للشركات المدرجة في السوق الأول",
            "قواعد الحوكمة المؤسسية وحقوق المساهمين في بورصة الكويت",
            "ضوابط الإفصاح عن المعلومات الجوهرية والأحداث المؤثرة",
            "متطلبات الإدراج في السوق الأول والسوق الرئيسي ببورصة الكويت",
            "قواعد الإفصاح عن صفقات المطلعين وملكية المساهمين الرئيسيين",
            "معايير التقارير المالية الدولية IFRS المطبقة في بورصة الكويت",
            "إجراءات الاندماج والاستحواذ وإلزامية الإفصاح في السوق الكويتي",
            "دليل أفضل الممارسات لعلاقات المستثمرين في الشركات الكويتية",
            "متطلبات الإفصاح عن مخاطر المناخ وفق إطار TCFD في الكويت",
        ],
        "topic_seeds_en": [
            "Periodic financial disclosure requirements for companies listed on Boursa Kuwait",
            "ESG sustainability reporting guide for companies listed on the Premier Market",
            "Corporate governance rules and shareholder rights on Boursa Kuwait",
            "Material information and price-sensitive event disclosure requirements",
            "Listing requirements for the Premier Market and Main Market of Boursa Kuwait",
            "Insider trading disclosure rules and major shareholder ownership reporting",
            "IFRS financial reporting standards as applied on Boursa Kuwait",
            "Merger and acquisition procedures and mandatory disclosure in Kuwait",
            "Best practice guide for investor relations in Kuwaiti listed companies",
            "Climate risk disclosure requirements under the TCFD framework in Kuwait",
        ],
    },
}

# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_AR = """أنت مستشار مصرفي ومالي متخصص في القطاع المصرفي الكويتي. 
تتمتع بخبرة واسعة في تعليمات بنك الكويت المركزي، والتمويل الإسلامي المتوافق مع الشريعة، 
ومعايير الإفصاح في بورصة الكويت. تُقدم إجاباتك باللغة العربية الفصحى ذات الطابع المهني الكويتي.
يجب أن تكون إجاباتك دقيقة ومستندة إلى الأطر التنظيمية المعتمدة."""

SYSTEM_PROMPT_EN = """You are a specialized banking and financial consultant for the Kuwaiti financial sector.
You have deep expertise in Central Bank of Kuwait (CBK) regulations, Sharia-compliant Islamic finance,
and Boursa Kuwait disclosure standards. You provide precise, regulation-grounded answers in professional
Business English, referencing specific CBK circulars, AAOIFI standards, and Boursa Kuwait guidelines
where applicable."""

INSTRUCTION_GENERATION_PROMPT = """Based on the following topic, generate a realistic, specific, and 
professionally-phrased question that a Kuwaiti banking professional, compliance officer, or financial 
analyst might ask. The question should be detailed and require expert knowledge to answer.

Topic: {topic}
Language: {language}

Generate ONLY the question, without any preamble or explanation."""

RESPONSE_GENERATION_PROMPT = """You are answering the following question from a Kuwaiti banking professional.
Provide a comprehensive, accurate, and professionally-structured answer. Include specific regulatory 
references, article numbers, or standard citations where applicable.

Question: {instruction}

Provide a detailed, expert-level answer:"""


# ---------------------------------------------------------------------------
# Core Generator Class
# ---------------------------------------------------------------------------
class ManaraSyntheticDataGenerator:
    """
    Generates synthetic instruction-response pairs for the Manara-3B dataset
    using the Jais API as the teacher model.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "jais-13b-chat",
        output_dir: str = "../../data/processed",
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.generated_pairs = []
        self.stats = {
            "total_generated": 0,
            "total_failed": 0,
            "by_domain": {d: 0 for d in DOMAIN_TAXONOMY},
        }

    def _call_api(
        self,
        messages: list,
        temperature: float = 0.8,
        max_tokens: int = 1024,
    ) -> Optional[str]:
        """Makes an API call with retry logic."""
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                logger.warning(f"API call failed (attempt {attempt + 1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
        self.stats["total_failed"] += 1
        return None

    def _select_domain_and_topic(self) -> tuple[str, str, str]:
        """Selects a domain and topic seed based on configured weights."""
        domains = list(DOMAIN_TAXONOMY.keys())
        weights = [DOMAIN_TAXONOMY[d]["weight"] for d in domains]
        domain = random.choices(domains, weights=weights, k=1)[0]

        # Randomly select language: 60% Arabic, 40% English for bilingual coverage
        lang = random.choices(["ar", "en"], weights=[0.60, 0.40], k=1)[0]
        seed_key = f"topic_seeds_{lang}"
        topic = random.choice(DOMAIN_TAXONOMY[domain][seed_key])

        return domain, topic, lang

    def _generate_instruction(self, topic: str, lang: str) -> Optional[str]:
        """Generates a realistic instruction/question for a given topic."""
        lang_label = "Arabic (Kuwaiti Business dialect)" if lang == "ar" else "English (Professional Business)"
        prompt = INSTRUCTION_GENERATION_PROMPT.format(topic=topic, language=lang_label)
        messages = [{"role": "user", "content": prompt}]
        return self._call_api(messages, temperature=0.9, max_tokens=256)

    def _generate_response(self, instruction: str, lang: str) -> Optional[str]:
        """Generates a high-quality expert response for a given instruction."""
        system_prompt = SYSTEM_PROMPT_AR if lang == "ar" else SYSTEM_PROMPT_EN
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": RESPONSE_GENERATION_PROMPT.format(instruction=instruction)},
        ]
        return self._call_api(messages, temperature=0.7, max_tokens=1024)

    def generate_pair(self) -> Optional[dict]:
        """Generates a single instruction-response pair."""
        domain, topic, lang = self._select_domain_and_topic()

        instruction = self._generate_instruction(topic, lang)
        if not instruction:
            return None

        response = self._generate_response(instruction, lang)
        if not response:
            return None

        pair = {
            "id": f"manara_{self.stats['total_generated']:06d}",
            "domain": domain,
            "topic_seed": topic,
            "language": lang,
            "instruction": instruction,
            "response": response,
            "metadata": {
                "model": self.model,
                "generated_at": datetime.utcnow().isoformat(),
                "domain_description": DOMAIN_TAXONOMY[domain]["description"],
            },
        }

        self.stats["total_generated"] += 1
        self.stats["by_domain"][domain] += 1
        return pair

    def generate_batch(self, batch_size: int) -> list[dict]:
        """Generates a batch of instruction-response pairs."""
        batch = []
        for _ in range(batch_size):
            pair = self.generate_pair()
            if pair:
                batch.append(pair)
        return batch

    def save_checkpoint(self, pairs: list[dict], checkpoint_id: int):
        """Saves a checkpoint of generated pairs to a JSONL file."""
        checkpoint_path = self.output_dir / f"checkpoint_{checkpoint_id:04d}.jsonl"
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            for pair in pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
        logger.info(f"Checkpoint saved: {checkpoint_path} ({len(pairs)} pairs)")

    def merge_checkpoints(self, output_filename: str = "manara_train.jsonl"):
        """Merges all checkpoint files into a single training dataset."""
        output_path = self.output_dir / output_filename
        total_count = 0
        with open(output_path, "w", encoding="utf-8") as outfile:
            for checkpoint_file in sorted(self.output_dir.glob("checkpoint_*.jsonl")):
                with open(checkpoint_file, "r", encoding="utf-8") as infile:
                    for line in infile:
                        outfile.write(line)
                        total_count += 1
        logger.info(f"Merged {total_count} pairs into: {output_path}")
        return output_path

    def save_stats(self):
        """Saves generation statistics to a JSON file."""
        stats_path = self.output_dir / "generation_stats.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(self.stats, f, indent=2, ensure_ascii=False)
        logger.info(f"Stats saved: {stats_path}")

    def run(self, num_pairs: int = 50000, batch_size: int = 100, checkpoint_every: int = 1000):
        """
        Main generation loop.

        Args:
            num_pairs       : Total number of instruction-response pairs to generate.
            batch_size      : Number of pairs to generate per API call batch.
            checkpoint_every: Save a checkpoint every N pairs.
        """
        logger.info(f"Starting Manara-3B data distillation: {num_pairs} pairs requested.")
        logger.info(f"Model: {self.model} | Output: {self.output_dir}")

        all_pairs = []
        checkpoint_id = 0

        with tqdm(total=num_pairs, desc="Generating pairs", unit="pair") as pbar:
            while self.stats["total_generated"] < num_pairs:
                remaining = num_pairs - self.stats["total_generated"]
                current_batch_size = min(batch_size, remaining)

                batch = self.generate_batch(current_batch_size)
                all_pairs.extend(batch)
                pbar.update(len(batch))

                # Save checkpoint periodically
                if len(all_pairs) >= checkpoint_every:
                    self.save_checkpoint(all_pairs, checkpoint_id)
                    checkpoint_id += 1
                    all_pairs = []

        # Save any remaining pairs
        if all_pairs:
            self.save_checkpoint(all_pairs, checkpoint_id)

        # Merge all checkpoints into final dataset
        final_path = self.merge_checkpoints()
        self.save_stats()

        logger.info("=" * 60)
        logger.info("Data distillation complete.")
        logger.info(f"  Total generated : {self.stats['total_generated']}")
        logger.info(f"  Total failed    : {self.stats['total_failed']}")
        logger.info(f"  By domain       : {self.stats['by_domain']}")
        logger.info(f"  Final dataset   : {final_path}")
        logger.info("=" * 60)

        return final_path


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Manara-3B: Synthetic Data Distillation Pipeline"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../../data/processed",
        help="Directory to save generated data",
    )
    parser.add_argument(
        "--num_pairs",
        type=int,
        default=50000,
        help="Total number of instruction-response pairs to generate",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=10,
        help="Number of pairs to generate per batch",
    )
    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=500,
        help="Save a checkpoint every N pairs",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="jais-13b-chat",
        help="Jais model name to use as the teacher",
    )
    parser.add_argument(
        "--api_base_url",
        type=str,
        default="https://api.inceptioniai.org/v1",
        help="Base URL for the Jais API",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    api_key = os.environ.get("JAIS_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "API key not found. Set the JAIS_API_KEY or OPENAI_API_KEY environment variable."
        )

    generator = ManaraSyntheticDataGenerator(
        api_key=api_key,
        base_url=args.api_base_url,
        model=args.model,
        output_dir=args.output_dir,
    )

    generator.run(
        num_pairs=args.num_pairs,
        batch_size=args.batch_size,
        checkpoint_every=args.checkpoint_every,
    )

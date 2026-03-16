from __future__ import annotations

import asyncio
import base64
import json
import random
import re
import time
import tomllib
from dataclasses import dataclass
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from WechatAPI import WechatAPIClient
from database.contacts_db import get_contact_from_db
from database.group_members_db import get_group_members_from_db
from database.messsagDB import MessageDB
from utils.decorators import on_at_message, on_text_message, schedule
from utils.plugin_base import PluginBase


SYSTEM_PROMPT = """你是一名中文群聊总结助手。

请根据用户提供的群聊消息记录，输出严格 JSON，不要输出任何额外解释。
JSON 必须包含以下字段：
{{
  "vibe": "一句话概括本群讨论风格（中文，20-40字）",
  "quote": "一句与今日话题相关或有启发性的名言/格言（中文，15-30字，不要加引号和出处）",
  "topics": [
    {{
      "title": "话题标题（中文，尽量短）",
      "heat": 1,
      "time_range": "HH:MM–HH:MM",
      "participants": ["参与者1", "参与者2"],
      "process": "只写发生了什么（中文，60-120字，忠于记录，不要脑补）",
      "rating": "一句评价（中文，10-30字）"
    }}
  ]
}}

要求：
1) 只输出 JSON（必须可被 json.loads 解析）。
2) topics 输出 1 到 {max_topics} 个，按热度从高到低排序。
3) heat 为 1-5 的整数（热度越高越“吵/热”）。
4) time_range 必须是 HH:MM–HH:MM（用中文破折号也可以，但优先用这个）。
5) participants 最多 5 个，用消息中出现的称呼即可。
6) 过程描述必须忠于聊天记录，不能编造不存在的信息。
"""


class UserError(Exception):
    """给最终用户看的清晰错误。"""


@dataclass(frozen=True)
class Topic:
    index: int
    title: str
    heat: int
    time_range: str
    participants: list[str]
    process: str
    rating: str
    accent: str


class JaysonChatSummary(PluginBase):
    description = "群聊总结：生成图片卡片并发送"
    author = "Jayson"
    version = "1.0.0"

    def __init__(self):
        super().__init__()
        self.plugin_dir = Path(__file__).resolve().parent
        self.config = self._load_config()

        basic_config = self.config.get("basic", {})
        plugin_config = self.config.get("JaysonChatSummary", {})

        self.enable = bool(basic_config.get("enable", False))
        self.commands = [
            str(item).strip() for item in plugin_config.get("commands", ["群聊总结"]) if str(item).strip()
        ] or ["群聊总结"]

        self.default_hours = int(plugin_config.get("default_hours", 12))
        self.max_messages = int(plugin_config.get("max_messages", 600))
        self.max_topics = int(plugin_config.get("max_topics", 4))
        self.random_template_enable = bool(plugin_config.get("random_template_enable", True))
        self.template_paths = self._load_template_paths(plugin_config)
        self.template_path = self.template_paths[0] if self.template_paths else (
            self.plugin_dir / "group_chat_summary_card_template.html"
        )

        self.api_base_url = str(plugin_config.get("openai_base_url", "")).strip()
        self.api_key = str(plugin_config.get("openai_api_key", "")).strip()
        self.model = str(plugin_config.get("openai_model", "")).strip()
        self.request_timeout = int(plugin_config.get("request_timeout", 60))

        self.html2image_url = str(
            plugin_config.get("html2image_url", "http://127.0.0.1:8000/api/html2image")
        ).strip()

        self.schedule_enable = bool(plugin_config.get("schedule_enable", False))
        self.schedule_hour = int(plugin_config.get("schedule_hour", 22))
        self.schedule_minute = int(plugin_config.get("schedule_minute", 30))
        self.schedule_second = int(plugin_config.get("schedule_second", 0))
        self.schedule_summary_hours = int(plugin_config.get("schedule_summary_hours", 12))
        self.schedule_random_delay_seconds = int(plugin_config.get("schedule_random_delay_seconds", 0))

        self.target_groups = [
            str(item).strip() for item in plugin_config.get("target_groups", []) if str(item).strip()
        ]

        self._last_schedule_fire_key: str | None = None

    def _load_config(self) -> dict[str, Any]:
        config_path = self.plugin_dir / "config.toml"
        with open(config_path, "rb") as file:
            return tomllib.load(file)

    def _load_template_paths(self, plugin_config: dict[str, Any]) -> list[Path]:
        configured_templates = plugin_config.get("template_files", [])
        if isinstance(configured_templates, list):
            template_paths = [
                self.plugin_dir / str(name).strip()
                for name in configured_templates
                if str(name).strip()
            ]
        else:
            template_paths = []

        if not template_paths:
            template_paths = sorted(self.plugin_dir.glob("group_chat_summary_card_template*.html"))

        return [path for path in template_paths if path.exists() and path.is_file()]

    def _pick_template_path(self) -> Path:
        if not self.template_paths:
            raise UserError("找不到可用的卡片模板文件。")
        if self.random_template_enable:
            return random.choice(self.template_paths)
        return self.template_paths[0]

    @on_text_message(priority=70)
    async def handle_text(self, bot: WechatAPIClient, message: dict):
        return await self._handle_message(bot, message, is_at=False)

    @on_at_message(priority=70)
    async def handle_at(self, bot: WechatAPIClient, message: dict):
        return await self._handle_message(bot, message, is_at=True)

    async def _handle_message(self, bot: WechatAPIClient, message: dict, *, is_at: bool) -> bool:
        if not self.enable:
            return True

        content = str(message.get("Content", "")).strip()
        if not content:
            return True

        matched = self._match_command(content, is_at=is_at)
        if not matched:
            return True

        to_wxid = str(message.get("FromWxid", "")).strip()
        if not to_wxid:
            return False

        args = matched[1]
        try:
            hours = self._parse_hours(args)
            image_bytes = await self._build_summary_image(bot=bot, chat_wxid=to_wxid, hours=hours)
            await bot.send_image_message(to_wxid, image=image_bytes)
        except UserError as exc:
            await bot.send_text_message(to_wxid, f"群聊总结失败：{exc}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("[JaysonChatSummary] 处理失败: {}", exc)
            await bot.send_text_message(to_wxid, "群聊总结失败：发生未预期错误，请查看日志。")

        return False

    def _match_command(self, content: str, *, is_at: bool) -> tuple[str, str] | None:
        if is_at:
            parts = [p for p in re.split(r"[\s\u2005]+", content.strip()) if p]
            if len(parts) >= 2:
                possible_command = parts[1]
                for command in self.commands:
                    if possible_command == command:
                        return command, " ".join(parts[2:]).strip()

        for command in self.commands:
            if content == command:
                return command, ""
            prefix = f"{command} "
            if content.startswith(prefix):
                return command, content[len(prefix) :].strip()
        return None

    def _parse_hours(self, args: str) -> int:
        args = str(args or "").strip()
        if not args:
            return max(1, int(self.default_hours))

        if not re.fullmatch(r"\d{1,3}", args):
            raise UserError("参数格式不对，请使用：群聊总结 或 群聊总结 7（数字代表小时）。")

        hours = int(args)
        if hours <= 0:
            raise UserError("小时数必须大于 0。")
        if hours > 72:
            raise UserError("小时数太大了，建议不超过 72 小时。")
        return hours

    def validate_runtime_config(self) -> None:
        if not self.api_base_url or not self.api_key or not self.model:
            raise UserError("请先在 JaysonChatSummary/config.toml 中填写 openai_base_url/openai_api_key/openai_model。")
        if not self.html2image_url:
            raise UserError("请先在 JaysonChatSummary/config.toml 中填写 html2image_url。")
        if not self.template_paths:
            raise UserError("找不到卡片模板文件，请检查 GroupChatSummary 目录中的模板文件。")

    def _extract_contact_name(self, contact: dict[str, Any] | None) -> str:
        if not isinstance(contact, dict):
            return ""

        candidates = [
            contact.get("remark"),
            contact.get("Remark"),
            contact.get("display_name"),
            contact.get("DisplayName"),
            contact.get("nickname"),
            contact.get("NickName"),
            contact.get("ChatRoomName"),
            contact.get("chatroom_name"),
            contact.get("name"),
        ]

        for value in candidates:
            if isinstance(value, dict):
                value = value.get("string")
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    async def _resolve_chatroom_name(self, bot: WechatAPIClient, chat_wxid: str) -> str:
        chat_wxid = str(chat_wxid or "").strip()
        if not chat_wxid:
            return ""

        # 1) 先从本地 contacts.db 拿（最快）
        try:
            local_contact = get_contact_from_db(chat_wxid)
            local_name = self._extract_contact_name(local_contact)
            if local_name and local_name != chat_wxid:
                return local_name
        except Exception:
            pass

        # 2) 你指定的方式：直接用 get_nickname(chat_wxid) 拿群名
        try:
            if hasattr(bot, "get_nickname"):
                nickname = await bot.get_nickname(chat_wxid)
                if isinstance(nickname, str) and nickname.strip() and nickname.strip() != chat_wxid:
                    return nickname.strip()
                # 有的实现可能返回 list
                if isinstance(nickname, list) and nickname:
                    first = str(nickname[0] or "").strip()
                    if first and first != chat_wxid:
                        return first
        except Exception:
            pass

        return chat_wxid

    async def _build_summary_image(self, *, bot: WechatAPIClient, chat_wxid: str, hours: int) -> bytes:
        self.validate_runtime_config()

        is_group = bool(str(chat_wxid).endswith("@chatroom"))
        now = datetime.now()
        start_time = now - timedelta(hours=hours)

        msg_db = MessageDB()
        messages = await msg_db.get_messages(
            start_time=start_time,
            end_time=now,
            from_wxid=chat_wxid,
            msg_type=1,
            is_group=is_group,
            limit=max(1, self.max_messages),
        )

        if not messages:
            raise UserError("这段时间内没有找到可总结的文本消息。")

        messages = list(reversed(messages))

        group_name = await self._resolve_chatroom_name(bot, chat_wxid)

        unique_senders = {
            str(getattr(msg, "sender_wxid", "") or "").strip()
            for msg in messages
            if str(getattr(msg, "sender_wxid", "") or "").strip()
        }

        display_name_map: dict[str, str] = {}
        unresolved: set[str] = set()

        # 1) 同步优先：群成员显示名 / 本地 contacts.db
        for sender_wxid in unique_senders:
            name = ""

            if is_group:
                try:
                    if hasattr(bot, "get_local_nickname"):
                        local_name = bot.get_local_nickname(sender_wxid, chat_wxid)
                        local_name = str(local_name or "").strip()
                        if local_name:
                            name = local_name
                except Exception:
                    pass

            if not name:
                try:
                    contact = get_contact_from_db(sender_wxid)
                    extracted = self._extract_contact_name(contact)
                    if extracted and extracted != sender_wxid:
                        name = extracted
                except Exception:
                    pass

            if name:
                display_name_map[sender_wxid] = name
            else:
                unresolved.add(sender_wxid)

        # 2) 异步兜底：批量走 get_nickname
        if unresolved and hasattr(bot, "get_nickname"):
            unresolved_list = sorted(unresolved)
            try:
                nicknames = await bot.get_nickname(unresolved_list)
                if isinstance(nicknames, list):
                    for wxid, nickname in zip(unresolved_list, nicknames, strict=False):
                        nickname = str(nickname or "").strip()
                        if nickname:
                            display_name_map[wxid] = nickname
            except Exception:
                pass

        for wxid in unique_senders:
            display_name_map.setdefault(wxid, wxid)

        def _display_name(wxid: str) -> str:
            wxid = str(wxid or "").strip()
            if not wxid:
                return "未知"
            return display_name_map.get(wxid) or wxid

        speaker_counts: dict[str, int] = {}
        for msg in messages:
            sender = str(getattr(msg, "sender_wxid", "") or "").strip()
            if not sender:
                continue
            speaker_counts[sender] = speaker_counts.get(sender, 0) + 1

        top_speakers = sorted(speaker_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        top_speakers_html = "".join(
            self._build_speaker_item(rank=i + 1, name=_display_name(wxid), count=count)
            for i, (wxid, count) in enumerate(top_speakers)
        )

        chat_lines: list[str] = []
        for msg in messages:
            sender_wxid = str(getattr(msg, "sender_wxid", "") or "").strip()
            content = str(getattr(msg, "content", "") or "").strip()
            ts = getattr(msg, "timestamp", None)
            if not content:
                continue
            if isinstance(ts, datetime):
                hhmm = ts.strftime("%H:%M")
            else:
                hhmm = "--:--"
            content = re.sub(r"\s+", " ", content)
            chat_lines.append(f"[{hhmm}] {_display_name(sender_wxid)}: {content}")

        prompt_header = (
            f"群聊：{group_name}\n"
            f"统计窗口：过去 {hours} 小时（{start_time.strftime('%Y-%m-%d %H:%M')} ~ {now.strftime('%Y-%m-%d %H:%M')}）\n"
            f"消息条数：{len(chat_lines)}\n"
            "请基于下面的消息记录完成总结：\n"
        )
        user_prompt = prompt_header + "\n".join(chat_lines)

        summary_data = self._call_llm_summary(user_prompt)
        vibe = str(summary_data.get("vibe", "")).strip()
        quote = str(summary_data.get("quote", "")).strip()
        topics_raw = summary_data.get("topics", [])
        if not vibe:
            raise UserError("AI 返回的 vibe 为空。")
        if not isinstance(topics_raw, list) or not topics_raw:
            raise UserError("AI 返回的 topics 为空。")

        accents = ["--a-cyan", "--a-violet", "--a-lime", "--a-amber"]
        topics: list[Topic] = []
        for idx, item in enumerate(topics_raw[: max(1, self.max_topics)], start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            process = str(item.get("process", "")).strip()
            rating = str(item.get("rating", "")).strip()
            time_range = str(item.get("time_range", "")).strip() or "--:--–--:--"
            participants_raw = item.get("participants", [])
            participants = (
                [str(p).strip() for p in participants_raw if str(p).strip()][:5]
                if isinstance(participants_raw, list)
                else []
            )

            heat = item.get("heat", 1)
            try:
                heat_int = int(heat)
            except Exception:
                heat_int = 1
            heat_int = max(1, min(heat_int, 5))

            if not title:
                title = f"话题 {idx}"
            if not process:
                process = "（过程缺失）"
            if not rating:
                rating = "（评价缺失）"

            topics.append(
                Topic(
                    index=idx,
                    title=title,
                    heat=heat_int,
                    time_range=time_range,
                    participants=participants,
                    process=process,
                    rating=rating,
                    accent=accents[(idx - 1) % len(accents)],
                )
            )

        if not topics:
            raise UserError("AI 返回的 topics 解析失败。")

        topics_html = "".join(self._build_topic_section(t) for t in topics)

        # ── 群聊速览面板数据 ──
        # 1) 问候语：根据当前小时判断
        hour = now.hour
        if 0 <= hour < 10:
            greeting = "早上好"
        elif 10 <= hour < 12:
            greeting = "中午好"
        elif 12 <= hour < 18:
            greeting = "下午好"
        else:
            greeting = "晚上好"

        # 2) 中文日期格式：2026年3月11日，星期三
        weekday_names = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
        cn_date = f"{now.year}年{now.month}月{now.day}日，{weekday_names[now.weekday()]}"

        # 3) 群成员总数 + 新增/离开人数
        member_count = 0
        joined_count = 0
        left_count = 0
        if is_group and hasattr(bot, "get_chatroom_member_list"):
            try:
                member_list = await bot.get_chatroom_member_list(chat_wxid)
                if isinstance(member_list, list):
                    member_count = len(member_list)
                    # 当前成员 wxid 集合
                    current_wxids = {
                        str(m.get("wxid") or m.get("Wxid") or m.get("UserName") or "").strip()
                        for m in member_list
                    }
                    current_wxids.discard("")

                    # 从数据库获取之前记录的成员列表进行对比
                    try:
                        old_members = get_group_members_from_db(chat_wxid)
                        if old_members:
                            old_wxids = {
                                str(m.get("wxid", "")).strip()
                                for m in old_members
                            }
                            old_wxids.discard("")
                            # 新加入 = 当前有但旧记录没有
                            joined_count = len(current_wxids - old_wxids)
                            # 离开 = 旧记录有但当前没有
                            left_count = len(old_wxids - current_wxids)
                    except Exception:
                        pass
            except Exception:
                pass

        # 4) 发言人数和消息条数
        speaker_count = len(unique_senders)
        msg_count = len(chat_lines)

        # 5) 熬夜大王：凌晨 0:00-5:59 发消息最多的人
        night_owl_counts: dict[str, int] = {}
        for msg in messages:
            ts = getattr(msg, "timestamp", None)
            if isinstance(ts, datetime) and 0 <= ts.hour < 6:
                sender = str(getattr(msg, "sender_wxid", "") or "").strip()
                if sender:
                    night_owl_counts[sender] = night_owl_counts.get(sender, 0) + 1
        night_owl_name = ""
        if night_owl_counts:
            night_owl_wxid = max(night_owl_counts, key=night_owl_counts.get)
            night_owl_name = _display_name(night_owl_wxid)

        # 6) 组装 overview HTML
        overview_html = self._build_overview_html(
            greeting=greeting,
            cn_date=cn_date,
            member_count=member_count,
            joined_count=joined_count,
            left_count=left_count,
            speaker_count=speaker_count,
            msg_count=msg_count,
            night_owl_name=night_owl_name,
            quote=quote,
        )

        template_path = self._pick_template_path()
        logger.info("[JaysonChatSummary] 本次使用模板: {}", template_path.name)
        template = template_path.read_text(encoding="utf-8")
        footer_note = f"生成时间 {now.strftime('%H:%M')} · 仅总结，不代表观点"
        html = (
            template.replace("{{group_name}}", escape(group_name))
            .replace("{{report_date}}", cn_date)
            .replace("{{vibe_line}}", escape(vibe))
            .replace("{{top_speakers_html}}", top_speakers_html)
            .replace("{{topics_html}}", topics_html)
            .replace("{{overview_html}}", overview_html)
            .replace("{{footer_note}}", escape(footer_note))
        )

        return self._render_html_to_image(html)

    def _call_llm_summary(self, user_prompt: str) -> dict[str, Any]:
        prompt = SYSTEM_PROMPT.format(max_topics=max(1, self.max_topics))
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
        }
        endpoint = self.api_base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = httpx.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=self.request_timeout,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise self._format_service_error("调用 AI 总结服务", exc) from exc

        data = response.json()
        message_content = self._extract_message_from_response(data)
        content = self._get_text_content(message_content)
        return self._extract_json_object(content)

    def _extract_message_from_response(self, data: dict[str, Any]) -> Any:
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first_choice = choices[0]
            if isinstance(first_choice, dict):
                message = first_choice.get("message")
                if isinstance(message, dict) and "content" in message:
                    return message.get("content")
                if "text" in first_choice:
                    return first_choice.get("text")

        output = data.get("output")
        if isinstance(output, list):
            parts: list[str] = []
            for item in output:
                if not isinstance(item, dict):
                    continue
                content_list = item.get("content")
                if isinstance(content_list, list):
                    for content_item in content_list:
                        if isinstance(content_item, dict) and isinstance(content_item.get("text"), str):
                            parts.append(content_item["text"])
                elif isinstance(item.get("text"), str):
                    parts.append(item["text"])
            if parts:
                return "\n".join(parts)

        if isinstance(data.get("output_text"), str):
            return data["output_text"]
        if isinstance(data.get("text"), str):
            return data["text"]

        raise UserError("AI 返回结构异常，无法读取总结结果。")

    def _get_text_content(self, message_content: Any) -> str:
        if isinstance(message_content, str):
            return message_content
        if isinstance(message_content, list):
            parts: list[str] = []
            for item in message_content:
                if isinstance(item, dict):
                    if isinstance(item.get("text"), str):
                        parts.append(item["text"])
                    elif item.get("type") == "text" and isinstance(item.get("content"), str):
                        parts.append(item["content"])
            return "\n".join(parts)
        if isinstance(message_content, dict):
            if isinstance(message_content.get("text"), str):
                return message_content["text"]
            if isinstance(message_content.get("content"), str):
                return message_content["content"]
        raise UserError("AI 返回内容格式无法识别。")

    def _extract_json_object(self, text: str) -> dict[str, Any]:
        text = str(text or "").strip()
        if text.startswith("{") and text.endswith("}"):
            return json.loads(text)
        matched = re.search(r"\{[\s\S]*\}", text)
        if not matched:
            raise UserError("AI 没有返回合法的 JSON 内容。")
        return json.loads(matched.group(0))

    def _format_service_error(self, service_name: str, exc: httpx.HTTPError) -> UserError:
        if isinstance(exc, httpx.HTTPStatusError):
            status_code = exc.response.status_code
            return UserError(f"{service_name}失败：服务暂时异常（状态码 {status_code}）。")
        if isinstance(exc, httpx.TimeoutException):
            return UserError(f"{service_name}失败：请求超时，请稍后重试。")
        if isinstance(exc, httpx.RequestError):
            return UserError(f"{service_name}失败：网络连接异常，请稍后重试。")
        return UserError(f"{service_name}失败：请求异常，请稍后重试。")

    def _render_html_to_image(self, html: str) -> bytes:
        payload = {
            "html": html,
            "image_type": "png",
            "element_id": "card",
            "element_padding": 24,
            "device_scale_factor": 2,
            "viewport_width": 1080,
            "viewport_height": 1920,
            "render_wait_ms": 450,
        }
        try:
            response = httpx.post(
                self.html2image_url,
                json=payload,
                timeout=self.request_timeout,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise self._format_service_error("调用图片生成服务", exc) from exc

        result = response.json()
        image_base64 = result.get("image_base64")
        if not image_base64:
            raise UserError("图片服务返回成功，但没有拿到 image_base64 字段。")

        return base64.b64decode(image_base64)

    def _build_speaker_item(self, *, rank: int, name: str, count: int) -> str:
        return (
            "<li class=\"speaker\">"
            "  <div class=\"speaker__left\">"
            f"    <div class=\"rank\">{rank}</div>"
            f"    <div class=\"name\">{escape(name)}</div>"
            "  </div>"
            f"  <div class=\"count\">{count} msgs</div>"
            "</li>"
        )

    def _build_topic_section(self, topic: Topic) -> str:
        heat_marks = "".join("<span class=\"flame\" aria-hidden=\"true\">🔥</span>" for _ in range(topic.heat))
        participants = " / ".join(escape(p) for p in topic.participants[:5])

        return (
            f"<section class=\"topic\" style=\"--topic-accent: var({topic.accent})\">"
            "  <div class=\"topic__left\">"
            f"    <div class=\"topic__index\">{topic.index}</div>"
            f"    <div class=\"topic__heat\" aria-label=\"热度\">{heat_marks}</div>"
            "  </div>"
            "  <div class=\"topic__body\">"
            f"    <div class=\"topic__title\">{escape(topic.title)}</div>"
            "    <div class=\"topic__meta\">"
            f"      <span class=\"pill\">Time {escape(topic.time_range)}</span>"
            f"      <span class=\"pill\">People {participants}</span>"
            "    </div>"
            f"    <div class=\"topic__process\">{escape(topic.process)}</div>"
            f"    <div class=\"topic__rating\">评价：{escape(topic.rating)}</div>"
            "  </div>"
            "</section>"
        )

    def _build_overview_html(
        self,
        *,
        greeting: str,
        cn_date: str,
        member_count: int,
        joined_count: int,
        left_count: int,
        speaker_count: int,
        msg_count: int,
        night_owl_name: str,
        quote: str,
    ) -> str:
        """生成"群聊速览"面板的 HTML 片段。"""
        # 问候语 + 日期
        parts = [
            f'<p class="overview-greeting">{escape(greeting)}，</p>',
            f'<p class="overview-date">{escape(cn_date)}</p>',
        ]

        # 群成员统计 + 新增/离开
        if member_count > 0:
            # 成员变动描述
            if joined_count > 0 and left_count > 0:
                change_text = f'{joined_count} 人加入，{left_count} 人离开，'
            elif joined_count > 0:
                change_text = f'{joined_count} 人加入，没有人离开，'
            elif left_count > 0:
                change_text = f'没有人加入，{left_count} 人离开，'
            else:
                change_text = '没有人加入，也没有人离开，'

            stats_line = (
                f'群内成员一共 <span class="highlight">{member_count}</span> 名，'
                f'{change_text}'
                f'共有 <span class="highlight">{speaker_count}</span> 人侃侃而谈 '
                f'<span class="highlight">{msg_count}</span> 句。'
            )
        else:
            stats_line = (
                f'共有 <span class="highlight">{speaker_count}</span> 人侃侃而谈 '
                f'<span class="highlight">{msg_count}</span> 句。'
            )
        parts.append(f'<p class="overview-stats">{stats_line}</p>')

        # 熬夜大王
        if night_owl_name:
            parts.append(
                f'<p class="overview-nightowl">🌙 熬夜大王：{escape(night_owl_name)}</p>'
            )

        # 每日名言
        if quote:
            parts.append(f'<p class="overview-quote">「{escape(quote)}」</p>')

        return "\n".join(parts)

    @schedule("cron", hour="*", minute="*", second="*")
    async def scheduled_summary(self, bot: WechatAPIClient):
        if not self.enable or not self.schedule_enable:
            return

        now = time.localtime()
        if now.tm_hour != self.schedule_hour or now.tm_min != self.schedule_minute or now.tm_sec != self.schedule_second:
            return

        fire_key = time.strftime("%Y%m%d-%H%M%S", now)
        if self._last_schedule_fire_key == fire_key:
            return
        self._last_schedule_fire_key = fire_key

        if self.schedule_random_delay_seconds > 0:
            delay_seconds = random.randint(0, self.schedule_random_delay_seconds)
            await asyncio.sleep(delay_seconds)

        groups = [g for g in self.target_groups if g.endswith("@chatroom")]
        if not groups:
            return

        success_count = 0
        failed_count = 0
        logger.info("[JaysonChatSummary] 定时任务开始，目标群数量: {}", len(groups))

        for group_wxid in groups:
            logger.info("[JaysonChatSummary] 开始处理群: {}", group_wxid)
            try:
                image_bytes = await self._build_summary_image(
                    bot=bot,
                    chat_wxid=group_wxid,
                    hours=max(1, int(self.schedule_summary_hours)),
                )
                await bot.send_image_message(group_wxid, image=image_bytes)
                success_count += 1
                logger.info("[JaysonChatSummary] 群 {} 定时发送成功", group_wxid)
            except UserError as exc:
                failed_count += 1
                logger.warning("[JaysonChatSummary] 群 {} 定时发送失败: {}", group_wxid, exc)
            except Exception as exc:  # noqa: BLE001
                failed_count += 1
                logger.exception("[JaysonChatSummary] 群 {} 定时发送异常: {}", group_wxid, exc)

        logger.info(
            "[JaysonChatSummary] 定时任务结束，成功 {} 个，失败 {} 个",
            success_count,
            failed_count,
        )

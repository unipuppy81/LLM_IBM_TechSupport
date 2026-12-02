# 08. UI/UX 개선 및 외부 도구

## 목적 및 구조

기존 카드형 UI에서 ChatGPT와 유사한 채팅 워크스페이스로 변경했다. 좌측은 새 대화/목록/복구/삭제, 중앙은 질문과 문서형 기술 답변 및 출처·진행 이벤트, 하단은 입력창과 V1/V2 선택. 기본 응답 흐름과 검증 계약은 유지한다. `chat_workspace.html`, `chat_workspace.css`, `chat_workspace.js`가 현재 UI 담당 파일이다. 기존 V1 전용 UI 및 백엔드와 구분한다.

대화 목록은 브라우저 localStorage에 저장된다. 같은 scheme/host/port와 같은 브라우저 프로필에서 유지되며 사이트 데이터 삭제, 다른 포트/브라우저에서는 동일 내역이 보이지 않을 수 있다. UI의 대화 기록과 모델의 대화 문맥은 다르다. API는 현재 질문·버전만 전달하며 Multi-turn 문맥 주입은 구현하지 않았다. 실시간 과정은 실제 서버 SSE 이벤트만 표시하며 V2에서 제공되지 않는 중간 이벤트나 LLM 내부 추론을 임의로 생성하지 않는다.

## 실제 사용 기술 및 변경점

| 기술 | 적용 및 범위 |
|---|---|
| [Hallmark](https://github.com/Nutlope/hallmark) | 공식 `skills/hallmark/SKILL.md`, `references/slop-test.md`의 선택 안티패턴 지침 수동 검토 및 수정; 자동 Skill 실행 아님 |
| [Impeccable](https://github.com/pbakaus/impeccable) | 공식 `skill/reference/audit.md` 참고 및 실제 CLI `impeccable@4.12.1 detect` 실행 |
| [Markdown-it](https://github.com/markdown-it/markdown-it) | 15.0.3 MIT, 실제 런타임 Markdown 렌더링 의존성 |
| HTML/CSS/JS | 정적 same-origin UI, 별도 프레임워크 없음 |
| LocalStorage / SSE | 브라우저 기록, 실행 진행 및 검증 후 최종 응답 |

Hallmark와 Impeccable은 디자인 개발/검사 도구이지 서비스 런타임 라이브러리가 아니다. Markdown-it은 실제 외부 라이브러리다. 선택한 UI 구조는 사용자의 ChatGPT형 요구를 유지하면서 디자인 안티패턴을 줄이는 방향이다.

| 개선 항목 | 적용 |
|---|---|
| 일반 중앙 정렬 환영 화면 | 좌측 정렬 기술 질의 중심 |
| 작은 조작 버튼 | 클릭 영역 44px 확대 |
| 입력 포커스 | visible outline |
| 불균일한 색·강조 | 중립 색 토큰 및 절제된 강조 |
| 작은 본문 텍스트 | 10/11px 크기 설정을 14px로 수정 |
| 평문 응답 | 승인된 답변 Markdown 제목/목록/표/코드 렌더링 |

IBM Plex Sans가 설치된 경우 우선 사용하며 번들 폰트는 없다. light mode 기준, WCAG 전체 준수나 Hallmark 모든 게이트 통과를 주장하지 않는다.

## 의존성 설치 및 검증

원본 설치 스크립트와 MIT 라이선스는 그대로 유지한다. npm 패키지를 임시 디렉터리에 내려받아 UMD 브라우저 번들의 실제 렌더링과 HTML·link·image 제한을 테스트한 뒤 `scripts/agent/chat_ui/markdown-it.min.js`에 복사한다. 원본 HTML 허용하지 않고 링크·이미지 렌더링 제한을 적용했다. CDN 및 Node 서버 런타임 불필요, 번들 누락 시 평문 fallback. 설치된 라이브러리 및 LICENSE는 함께 보존한다.

```powershell
# 스크립트를 검토하고 신뢰하는 경우, 이 프로세스에 한해 실행 정책 적용
powershell -NoProfile -ExecutionPolicy Bypass -File IBMTechSupport/docs/install_ui_dependencies.ps1
node --check IBMTechSupport/scripts/agent/chat_ui/chat_workspace.js
node IBMTechSupport/scripts/agent/test_chat_workspace.cjs
# 실행 중인 서버 검사
npx impeccable@4.12.1 detect http://127.0.0.1:8000/chat
$LASTEXITCODE
```

12월 1일 설치: `PASS: real markdown-it rendering and HTML/link/image restrictions`, npm markdown-it@15.0.3, bundle SHA256 `391F2AA638E75E6C7859D0A5C5650EF0956722A45998F17E05B83BC655778E1E`. Docker 내 100,786 bytes 확인. 파일 설치 및 Docker 빌드는 07 참조.

## 공식 디자인 검사의 실제 결과

1. HTML 파일 단독 검사에서 절대 `/chat-assets/chat_workspace.css` 경로 해석 실패, flat-type-hierarchy 1개(불완전 검사). CSS 단독은 regex 검사만 수행해 전체 검사가 아니다.
2. 실제 로컬 URL 검사에서 `[tiny-text] 11px body text` 1개 검출.
3. 10/11px font-size 설정을 14px로 변경 후 재검사: 경고 출력 없음.
4. 최종 Docker URL 검사에서도 경고 출력 없음. 종료 코드가 별도로 제공되지는 않아 완전 무결점이나 모든 규칙 통과로 표현하지 않는다.

최종 SSE 10/10, 라이브 V1→V2→V1 프로토콜 smoke PASS, Docker Healthy(07 문서). 브라우저 저장·복구 및 모든 실제 Markdown 화면의 시각 검증, 모바일·키보드 접근성 전수, 장시간 부하는 미완료. 향후 Multi-turn, 기록 내보내기/보존 정책, 실제 응답 상태 기반 디자인 검사 등을 검토할 수 있으나 현 기능으로 주장하지 않는다.

원본: `ui_design_audit.md`, `install_ui_dependencies.ps1`, `third_party/markdown-it.LICENSE.txt`, `Depolyment.txt`의 초기 UI 기록. 보완: 사용자 npm 설치·Impeccable 출력·CSS 수정·최종 Docker 검증 로그. 기존 문서의 “CLI 미실행” 상태를 최신 실제 실행으로 갱신했다.

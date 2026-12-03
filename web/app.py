"""FastAPI web application for LoL Esports Stats."""

from hashlib import sha1
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import champion_assets, db, prob_win

app = FastAPI(title="LoL Esports Stats")

BASE_DIR = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")
templates.env.globals["champion_image_url"] = champion_assets.get_champion_square_url


def _static_url(filename: str) -> str:
    static_path = BASE_DIR / "static" / filename
    version = "1"
    try:
        version = sha1(static_path.read_bytes()).hexdigest()[:12]
    except OSError:
        pass
    return f"/static/{filename}?v={version}"


templates.env.globals["static_url"] = _static_url


# ----- AUTOCOMPLETE API -----


@app.get("/api/autocomplete")
async def autocomplete(q: str = Query(""), mode: str = Query("players")):
    if len(q) < 2:
        return JSONResponse([])
    if mode == "teams":
        results = db.search_teams(q)
        return JSONResponse(
            [
                {"label": r["teamname"], "sub": r.get("league_label", r["league"])}
                for r in results.to_dict("records")
            ]
        )
    else:
        results = db.search_players(q)
        return JSONResponse(
            [
                {
                    "label": r["playername"],
                    "sub": f"{r['teamname']} ({r['position']}, {r.get('league_label', r['league'])})",
                }
                for r in results.to_dict("records")
            ]
        )


@app.get("/api/series_games")
async def series_games(
    team1: str = Query(""),
    team2: str = Query(""),
    date: str = Query(""),
):
    """Return all games in a series between two teams on a given date."""
    if not team1 or not team2 or not date:
        return JSONResponse([])
    games = db.get_series_games(team1, team2, date)
    return JSONResponse(champion_assets.enrich_series_games(games))


# ----- HOME -----


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    recent = db.get_home_recent_series(limit=25)
    leagues = db.get_active_leagues()
    upcoming = db.get_upcoming_matches(limit=8)
    upcoming_meta = db.get_upcoming_matches_meta()
    analytics_summary = db.get_home_analytics_summary()
    power_rankings = db.get_power_rankings(limit=10)
    league_trends = db.get_league_trends(limit=6)
    model_watchlist = db.get_home_model_watchlist(limit=6)
    edge_highlights = db.get_home_edge_highlights(limit=5)
    return templates.TemplateResponse(
        "home.html",
        {
            "request": request,
            "recent_series": recent.to_dict("records"),
            "active_leagues": leagues.to_dict("records"),
            "upcoming_matches": upcoming.to_dict("records"),
            "upcoming_meta": upcoming_meta,
            "analytics_summary": analytics_summary,
            "power_rankings": power_rankings.to_dict("records"),
            "league_trends": league_trends.to_dict("records"),
            "model_watchlist": model_watchlist.to_dict("records"),
            "edge_highlights": edge_highlights.to_dict("records"),
        },
    )


@app.get("/upcoming", response_class=HTMLResponse)
async def upcoming(
    request: Request,
    league: str = Query(None),
):
    upcoming_matches = db.get_upcoming_matches(limit=100, league=league)
    upcoming_leagues = db.get_upcoming_match_leagues()
    upcoming_meta = db.get_upcoming_matches_meta()
    return templates.TemplateResponse(
        "upcoming.html",
        {
            "request": request,
            "rows": upcoming_matches.to_dict("records"),
            "league": league,
            "available_leagues": upcoming_leagues.to_dict("records"),
            "upcoming_meta": upcoming_meta,
        },
    )


@app.get("/prob-win", response_class=HTMLResponse)
async def prob_win_page(
    request: Request,
    match_id: str = Query(None),
    league: str = Query(None),
):
    upcoming_matches = db.get_upcoming_matches(limit=24, league=league)
    rows = upcoming_matches.to_dict("records")
    match_ids = [row.get("match_id") for row in rows if row.get("match_id")]
    predictions = db.get_prob_win_matches(match_ids)
    predictions_map = {
        row["match_id"]: row
        for row in predictions.to_dict("records")
        if row.get("match_id")
    }

    board_rows = []
    for row in rows:
        card = dict(row)
        prediction = predictions_map.get(card.get("match_id"))
        if prediction:
            card["winner_market"] = {
                "available": bool(prediction.get("winner_available")),
                "error": prediction.get("winner_error"),
                "team1_name": card.get("team1"),
                "team2_name": card.get("team2"),
                "team1_win_prob": prediction.get("team1_win_prob"),
                "team2_win_prob": prediction.get("team2_win_prob"),
                "team1_win_pct": prediction.get("team1_win_pct"),
                "team2_win_pct": prediction.get("team2_win_pct"),
                "team1_fair_odds": prediction.get("team1_fair_odds"),
                "team2_fair_odds": prediction.get("team2_fair_odds"),
                "favorite_name": prediction.get("favorite_name"),
                "favorite_prob_pct": prediction.get("favorite_prob_pct"),
                "warnings": [],
            }
        else:
            card["winner_market"] = None
        board_rows.append(card)

    selected_match = (
        db.get_upcoming_match(match_id) if match_id else (rows[0] if rows else None)
    )
    detail = (
        db.get_prob_win_detail(selected_match["match_id"]) if selected_match else None
    )
    if detail is None and selected_match:
        detail = prob_win.build_prob_win_detail(selected_match)
    if detail and selected_match:
        detail = dict(detail)
        explainability_match = detail.get("match") or selected_match
        detail["explainability"] = prob_win.build_match_explainability(
            explainability_match
        )
    upcoming_meta = db.get_upcoming_matches_meta()
    available_leagues = db.get_upcoming_match_leagues()
    return templates.TemplateResponse(
        "prob_win.html",
        {
            "request": request,
            "rows": board_rows,
            "selected_match_id": (
                selected_match.get("match_id") if selected_match else None
            ),
            "detail": detail,
            "league": league,
            "available_leagues": available_leagues.to_dict("records"),
            "upcoming_meta": upcoming_meta,
        },
    )


@app.get("/edge-board", response_class=HTMLResponse)
async def edge_board_page(
    request: Request,
    league: str = Query(None),
    bookmaker: str = Query(None),
    recommended_only: str = Query("1"),
    limit: int = Query(80, ge=1, le=300),
):
    show_recommended_only = str(recommended_only).strip().lower() not in {
        "",
        "0",
        "false",
        "no",
    }
    rows_df = db.get_edge_board(
        limit=limit,
        league=league or None,
        bookmaker=bookmaker or None,
        recommended_only=show_recommended_only,
    )
    leagues_df = db.get_upcoming_match_leagues()
    bookmakers_df = db.get_edge_board_bookmakers()
    edge_meta = db.get_edge_board_meta()
    # Missing values must reach the template as None: NaN is truthy in Jinja and
    # would render as "nan" and mark unscored rows as recommended bets.
    rows = rows_df.astype(object).where(rows_df.notna(), None).to_dict("records")
    return templates.TemplateResponse(
        "edge_board.html",
        {
            "request": request,
            "rows": rows,
            "league": league or "",
            "bookmaker": bookmaker or "",
            "recommended_only": show_recommended_only,
            "limit": limit,
            "available_leagues": leagues_df.to_dict("records"),
            "available_bookmakers": bookmakers_df.to_dict("records"),
            "edge_meta": edge_meta,
        },
    )


@app.get("/search", response_class=HTMLResponse)
async def search(request: Request, q: str = Query("")):
    if not q.strip():
        return RedirectResponse("/")
    players = db.search_players(q)
    teams = db.search_teams(q)
    return templates.TemplateResponse(
        "search.html",
        {
            "request": request,
            "query": q,
            "players": players.to_dict("records"),
            "teams": teams.to_dict("records"),
        },
    )


# ----- PLAYER -----


@app.get("/player/{name}", response_class=HTMLResponse)
async def player(
    request: Request,
    name: str,
    year: int = Query(None),
    split: str = Query(None),
):
    info = db.get_player_info(name)
    if not info:
        return templates.TemplateResponse(
            "404.html",
            {"request": request, "message": f"Player '{name}' not found"},
            status_code=404,
        )
    career = db.get_player_career_stats(name, year=year, split=split)
    by_year = db.get_player_by_year(name)
    recent = db.get_player_recent_games(name, year=year, split=split)
    splits = db.get_player_splits(name)
    analytics = db.get_player_analytics_summary(name, year=year, split=split)
    role_benchmark = db.get_player_role_benchmark(name, year=year, split=split)
    champion_analytics = db.get_player_champion_analytics(
        name,
        year=year,
        split=split,
    )
    return templates.TemplateResponse(
        "player.html",
        {
            "request": request,
            "info": info,
            "career": career,
            "by_year": by_year.to_dict("records"),
            "recent_games": recent.to_dict("records"),
            "available_splits": splits.to_dict("records"),
            "filter_year": year,
            "filter_split": split,
            "analytics": analytics,
            "role_benchmark": role_benchmark,
            "champion_analytics": champion_analytics.to_dict("records"),
        },
    )


# ----- TEAM -----


@app.get("/team/{name}", response_class=HTMLResponse)
async def team(request: Request, name: str):
    info = db.get_team_info(name)
    if not info:
        return templates.TemplateResponse(
            "404.html",
            {"request": request, "message": f"Team '{name}' not found"},
            status_code=404,
        )
    actual_name = info["teamname"]
    roster = db.get_team_roster(actual_name)
    stats = db.get_team_stats_by_split(actual_name)
    titles = db.get_team_titles(actual_name)
    recent = db.get_team_recent_series(actual_name)
    betting = db.get_team_betting_stats(actual_name)
    wr_by_split = db.get_team_winrate_by_split(actual_name)
    form = db.get_team_form(actual_name, limit=10)
    analytics = db.get_team_analytics_summary(actual_name)
    player_impact = db.get_team_player_impact(actual_name)
    signature_champions = db.get_team_signature_champions(actual_name)
    patch_profile = db.get_team_patch_profile(actual_name)
    return templates.TemplateResponse(
        "team.html",
        {
            "request": request,
            "info": info,
            "roster": roster.to_dict("records"),
            "stats_by_split": stats.to_dict("records"),
            "titles": titles.to_dict("records"),
            "recent_series": recent.to_dict("records"),
            "betting": betting,
            "wr_by_split": wr_by_split.to_dict("records"),
            "form": form.to_dict("records"),
            "analytics": analytics,
            "player_impact": player_impact.to_dict("records"),
            "signature_champions": signature_champions.to_dict("records"),
            "patch_profile": patch_profile.to_dict("records"),
        },
    )


# ----- TOURNAMENT -----


@app.get("/tournaments", response_class=HTMLResponse)
async def tournaments_list(request: Request):
    leagues = db.get_tournament_leagues()
    return templates.TemplateResponse(
        "tournaments.html",
        {
            "request": request,
            "leagues": leagues.to_dict("records"),
        },
    )


@app.get("/tournament/{league}/{year}", response_class=HTMLResponse)
async def tournament(request: Request, league: str, year: int):
    results = db.get_tournament_results(league, year)
    champion = db.get_tournament_champion(league, year)
    years = db.get_tournament_years(league)
    return templates.TemplateResponse(
        "tournament.html",
        {
            "request": request,
            "league": league,
            "year": year,
            "results": results.to_dict("records"),
            "champions": champion.to_dict("records"),
            "available_years": years["year"].tolist(),
        },
    )


# ----- GAME -----


@app.get("/game/{gameid:path}", response_class=HTMLResponse)
async def game(request: Request, gameid: str):
    players = db.get_game_players(gameid)
    teams = db.get_game_teams(gameid)
    if len(teams) == 0:
        return templates.TemplateResponse(
            "404.html",
            {"request": request, "message": f"Game '{gameid}' not found"},
            status_code=404,
        )
    game_analytics = db.get_game_analytics_summary(gameid)
    team_backdrop = db.get_game_team_backdrop(gameid)
    lane_matchups = db.get_game_lane_matchups(gameid)
    return templates.TemplateResponse(
        "game.html",
        {
            "request": request,
            "gameid": gameid,
            "players": players.to_dict("records"),
            "teams": teams.to_dict("records"),
            "game_analytics": game_analytics,
            "team_backdrop": team_backdrop.to_dict("records"),
            "lane_matchups": lane_matchups.to_dict("records"),
        },
    )


# ----- COMPARE -----


@app.get("/compare", response_class=HTMLResponse)
async def compare(
    request: Request,
    p1: str = Query(""),
    p2: str = Query(""),
    mode: str = Query("players"),
    split: str = Query(None),
):
    if mode == "teams":
        if not p1 or not p2:
            return templates.TemplateResponse(
                "compare.html",
                {
                    "request": request,
                    "p1": p1,
                    "p2": p2,
                    "mode": "teams",
                    "comparison": None,
                    "h2h": None,
                    "h2h_series": None,
                    "h2h_summary": None,
                    "gen1": None,
                    "gen2": None,
                    "bet1": None,
                    "bet2": None,
                    "form1": [],
                    "form2": [],
                    "target_split": split,
                },
            )

        # Split is formatted as "YEAR-LEAGUE-SPLIT-PLAYOFFS", e.g. "2024-LCK-Spring-0" or "all"
        target_year = None
        target_league = None
        target_split_name = None
        target_playoffs = None

        if split and split != "all":
            parts = split.split("-")
            if len(parts) >= 4:
                target_year = int(parts[0])
                target_league = parts[1]
                target_split_name = parts[2]
                target_playoffs = int(parts[3])

        comparison = db.get_team_comparison(
            p1,
            p2,
            year=target_year,
            split=target_split_name,
            playoffs=target_playoffs,
            league=target_league,
        )
        h2h_series = db.get_team_head_to_head(
            p1,
            p2,
            year=target_year,
            split=target_split_name,
            playoffs=target_playoffs,
            league=target_league,
        )
        h2h_summary = db.get_team_h2h_summary(
            p1,
            p2,
            year=target_year,
            split=target_split_name,
            playoffs=target_playoffs,
            league=target_league,
        )
        rows = comparison.to_dict("records")
        # resolve exact names from comparison rows
        name1 = rows[0]["teamname"] if rows else p1
        name2 = rows[1]["teamname"] if len(rows) > 1 else p2
        gen1 = db.get_team_betting_stats(name1)
        gen2 = db.get_team_betting_stats(name2)
        bet1 = db.get_team_betting_stats(
            name1,
            year=target_year,
            split=target_split_name,
            playoffs=target_playoffs,
            league=target_league,
            h2h_opponent=name2,
        )
        bet2 = db.get_team_betting_stats(
            name2,
            year=target_year,
            split=target_split_name,
            playoffs=target_playoffs,
            league=target_league,
            h2h_opponent=name1,
        )
        form1 = db.get_team_form(name1, limit=10).to_dict("records")
        form2 = db.get_team_form(name2, limit=10).to_dict("records")
        h2h_by_split = db.get_team_h2h_by_split(name1, name2)
        return templates.TemplateResponse(
            "compare.html",
            {
                "request": request,
                "p1": p1,
                "p2": p2,
                "mode": "teams",
                "comparison": rows,
                "h2h": None,
                "h2h_series": h2h_series.to_dict("records"),
                "h2h_summary": h2h_summary,
                "gen1": gen1,
                "gen2": gen2,
                "bet1": bet1,
                "bet2": bet2,
                "form1": form1,
                "form2": form2,
                "name1": name1,
                "name2": name2,
                "h2h_by_split": h2h_by_split,
                "target_split": split or "all",
            },
        )
    else:
        if not p1 or not p2:
            return templates.TemplateResponse(
                "compare.html",
                {
                    "request": request,
                    "p1": p1,
                    "p2": p2,
                    "mode": "players",
                    "comparison": None,
                    "h2h": None,
                    "h2h_series": None,
                    "h2h_summary": None,
                },
            )
        comparison = db.get_player_comparison(p1, p2)
        h2h = db.get_head_to_head(p1, p2)
        return templates.TemplateResponse(
            "compare.html",
            {
                "request": request,
                "p1": p1,
                "p2": p2,
                "mode": "players",
                "comparison": comparison.to_dict("records"),
                "h2h": h2h.to_dict("records")[0] if len(h2h) > 0 else None,
                "h2h_series": None,
                "h2h_summary": None,
            },
        )


# ----- RANKINGS -----


@app.get("/rankings", response_class=HTMLResponse)
async def rankings(
    request: Request,
    stat: str = Query("kda"),
    position: str = Query(None),
    league: str = Query(None),
    year: int = Query(None),
    split: str = Query(None),
    min_games: int = Query(30),
):
    data = db.get_player_rankings(
        stat=stat,
        position=position,
        league=league,
        year=year,
        split=split,
        min_games=min_games,
    )
    years = db.get_available_years()
    leagues = db.get_available_leagues()
    splits = db.get_available_splits()
    return templates.TemplateResponse(
        "rankings.html",
        {
            "request": request,
            "rankings": data.to_dict("records"),
            "stat": stat,
            "position": position,
            "league": league,
            "year": year,
            "split": split,
            "min_games": min_games,
            "available_years": years,
            "available_leagues": leagues,
            "available_splits": splits,
        },
    )


# ----- TEAM TRENDS -----


@app.get("/team-trends", response_class=HTMLResponse)
@app.get("/betting", response_class=HTMLResponse, include_in_schema=False)
async def team_trends(
    request: Request,
    league: str = Query(None),
    year: str = Query(None),
    split: str = Query(None),
    playoffs: str = Query(None),
    team: str = Query(""),
):
    year_int = int(year) if year else None
    playoffs_int = int(playoffs) if playoffs and playoffs.strip() != "" else None
    league = league or None
    split = split or None

    data = db.get_betting_stats(
        team=team or None,
        league=league,
        year=year_int,
        split=split,
        playoffs=playoffs_int,
    )
    available_leagues, available_years, available_splits = db.get_betting_filters()
    return templates.TemplateResponse(
        "betting.html",
        {
            "request": request,
            "rows": data.to_dict("records"),
            "league": league,
            "year": year_int,
            "split": split,
            "playoffs": playoffs_int,
            "team": team,
            "available_leagues": available_leagues,
            "available_years": available_years,
            "available_splits": available_splits,
        },
    )

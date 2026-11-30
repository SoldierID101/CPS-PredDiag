"""D26: presentation only, preserving D25 diagnostic outputs and local history."""
from __future__ import annotations

import numpy as np
import pandas as pd

from shadow_research_pipeline import list_files, run_file, chart_data, SENSORS

SCENARIOS = {2: '2 — DHSV (целевое событие)', 0: '0 — нормальная работа', 9: '9 — контрольное нарушение'}
STATUS_LABELS = {
    'warning': 'Предупреждение DHSV',
    'below_threshold': 'Оценка ниже порога',
    'qc_abstention': 'Отказ QC',
    'ml_unavailable': 'ML недоступен',
}
STATUS_COLORS = ['#d97706', '#2563eb', '#94a3b8', '#a855f7']
SENSOR_LABELS = {
    'P-PDG': ('Забойное давление', 'Па'),
    'P-TPT': ('Давление на подводной фонтанной арматуре', 'Па'),
    'P-MON-CKP': ('Давление перед добычным дросселем', 'Па'),
    'T-TPT': ('Температура на подводной фонтанной арматуре', '°C'),
}
QC_SENSORS = ('P-MON-CKP', 'P-TPT', 'T-TPT')


def status_label(status):
    return STATUS_LABELS.get(str(status), 'Неизвестный статус')


def quality_details(row):
    """Explain recorded QC flags, without inferring physical sensor failure."""
    result = []
    for sensor in QC_SENSORS:
        coverage = row.get(f'qc_{sensor}_coverage')
        available = row.get(f'qc_{sensor}_available')
        frozen = row.get(f'qc_{sensor}_frozen')
        if pd.isna(available) or pd.isna(frozen) or pd.isna(coverage):
            reason = 'Нет сведений QC'
        elif not available:
            reason = 'Покрытие ниже 90%'
        elif frozen:
            reason = 'Постоянные значения в окне'
        else:
            reason = 'Критерий выполнен'
        result.append({'Датчик': sensor, 'Покрытие': f'{100*coverage:.1f}%' if pd.notna(coverage) else '—',
                       'Результат проверки': reason})
    return pd.DataFrame(result)


def initial_decision(table, onset):
    """Prefer the first retained warning in the pre-event horizon for demonstration."""
    if table.empty:
        return None
    if onset is not None:
        event = pd.Timestamp(onset)
        t = pd.to_datetime(table['decision_time'])
        mask = table['advisory_retained_ml_start'].fillna(False) & (t < event) & (t >= event-pd.Timedelta(minutes=30))
        positions = np.flatnonzero(mask.to_numpy(dtype=bool))
        if len(positions):
            return int(positions[0])
    return len(table)-1


def status_chart_data(table):
    """One visible marker per recorded decision; no interpolation of QC states."""
    data = table[['decision_time', 'advisory_status', 'model_score']].copy()
    data['decision_time'] = pd.to_datetime(data['decision_time'])
    data['status_ru'] = data['advisory_status'].map(status_label)
    return data


def sensor_view_data(frame, sensor):
    """Display-only minute medians in original units; preserve gaps."""
    if sensor not in frame or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame(columns=['time', 'value', 'segment'])
    s = pd.to_numeric(frame[sensor], errors='coerce').astype('float64').replace([np.inf, -np.inf], np.nan)
    s = s.resample('60s').median()
    data = s.rename('value').rename_axis('time').reset_index()
    data['segment'] = (data['value'].isna() | data['value'].shift().isna()).cumsum()
    return data


def render(st):
    import altair as alt

    st.subheader('Предсказательная диагностика DHSV · 30 минут')
    st.caption('Logistic Regression + Quality Agent · Shadow mode · историческое воспроизведение')
    st.warning('Исследовательский прототип, не для промышленного управления: оценка ML не калибрована и не является вероятностью отказа. '
               'Отказ QC — неизвестное состояние, а не исправность. ML и QC не изменяют решения Coordinator. '
               'Известны ошибочные DHSV-предупреждения при других нарушениях.')
    with st.sidebar:
        event_class = st.selectbox('Сценарий (по историческому каталогу)', [2, 0, 9],
                                   format_func=lambda c: SCENARIOS[c], key='d26_class')
        files = list_files(event_class)
        if not files:
            st.error('В выбранном каталоге нет WELL-*.parquet')
            return
        selected = st.selectbox('Файл телеметрии', files, format_func=lambda p: p.name, key=f'd26_file_{event_class}')
        st.caption('История: 900 с · признаки: 300 с · шаг: 300 с. Порог 0,8; 1 подтверждение.')
        clicked = st.button('Запустить DHSV-30', type='primary', key='d26_run')
    if clicked:
        st.session_state.pop('d26_replay', None)
        st.session_state.pop('d26_decision', None)
        try:
            with st.spinner('Историческое воспроизведение...'):
                result = run_file(selected)
        except Exception as exc:
            st.error(f'Не удалось выполнить воспроизведение: {exc}')
            return
        st.session_state['d26_replay'] = (str(selected), result)
    saved = st.session_state.get('d26_replay')
    if not saved or saved[0] != str(selected):
        st.info('Выберите файл и запустите воспроизведение.')
        return
    frame, table, base, summary, dest = saved[1]
    qc = summary['advisory']
    onset = summary['file_onset_class2']
    st.caption(f"{selected.name} · {summary['model_version']} · скважина в обучении: {'да' if summary['training_well'] else 'нет'}")
    a,b,c,d = st.columns(4)
    lead = qc['first_retained_start_lead_minutes']
    a.metric('Сохранённое предупреждение', f'{lead:.2f} мин' if lead is not None else '—')
    b.metric('Покрытие ML + QC', f"{100*qc['coverage']:.1f}%" if qc['coverage'] is not None else '—')
    c.metric('Активные ML / ML + QC', f"{summary['alarm_active_decisions']} / {qc['active_decisions']}")
    d.metric('Отказы QC', qc['qc_abstentions'])
    st.caption('Заблаговременность отсчитывается до первого размеченного класса 2, а не до физического начала отказа. '
               'Ретроспективный пример не является независимой оценкой качества.')
    st.write(f"Первый класс 2 по разметке: {onset or 'не наблюдался в файле'}")
    if table.empty:
        st.info('Нет запланированных точек с непрерывной историей. Прогноз не сформирован.')
        return
    st.markdown('#### Заключение в выбранный момент')
    i = st.selectbox('Момент диагностического решения', range(len(table)), index=initial_decision(table, onset),
                     format_func=lambda j: str(table.iloc[j]['decision_time']).replace('T', ' '), key='d26_decision')
    row = table.iloc[i]
    status = row['advisory_status']
    message = status_label(status)
    if status == 'warning':
        st.warning(message + ' — ML достиг порога, критерий QC выполнен.')
    elif status == 'below_threshold':
        st.info(message + ' — не подтверждает исправность оборудования.')
    else:
        st.info(message + ' — итоговое состояние не определено.')
    score = row['model_score']
    st.write(f"Исходная оценка ML: {score:.4f}" if pd.notna(score) else 'Исходная оценка ML отсутствует')
    st.caption(f"Непостоянных доступных датчиков: {row['qc_usable_nonfrozen_sensors']} / 3; требуется не менее двух.")
    st.dataframe(quality_details(row), hide_index=True, use_container_width=True)
    st.caption('Постоянные значения сами по себе не доказывают неисправность датчика.')

    st.markdown('#### Динамика оценки и допуск QC')
    data = chart_data(table)
    x = alt.X('decision_time:T', title='Время измерения', axis=alt.Axis(format='%H:%M', tickCount=8))
    y = alt.Y('model_score:Q', title='Некалиброванная оценка ML', scale=alt.Scale(domain=[0,1]))
    score_chart = alt.Chart(data).mark_line(point=True, color='#438bcf').encode(x=x, y=y, detail='segment:N', tooltip=['decision_time:T','model_score:Q'])
    threshold = alt.Chart(pd.DataFrame({'threshold':[summary['threshold']]})).mark_rule(color='#d97706', strokeDash=[5,4]).encode(y='threshold:Q')
    starts = alt.Chart(data.loc[data['alarm_new_start'].eq(True)]).mark_point(color='#e11d48', filled=True, size=90).encode(x=x,y=y,tooltip=['decision_time:T','model_score:Q'])
    chart = score_chart + threshold + starts
    if onset:
        chart = chart + alt.Chart(pd.DataFrame({'decision_time':[pd.Timestamp(onset)]})).mark_rule(color='#64748b', strokeWidth=2).encode(x=x)
    selected_marker = alt.Chart(pd.DataFrame({'decision_time':[pd.Timestamp(row['decision_time'])]})).mark_rule(color='#a855f7', strokeDash=[3,3]).encode(x=x)
    st.altair_chart((chart + selected_marker).properties(height=300), use_container_width=True)
    st.caption('Синяя линия — ML; оранжевый пунктир — порог; красная точка — новое начало ML; серая вертикаль — класс 2; фиолетовая — выбранный момент.')
    qc_data = status_chart_data(table)
    st.altair_chart(alt.Chart(qc_data).mark_tick(thickness=4, size=24).encode(
        x=x, y=alt.Y('status_ru:N', title=None, sort=list(STATUS_LABELS.values()), axis=alt.Axis(labelLimit=260)),
        color=alt.Color('status_ru:N', legend=None, scale=alt.Scale(domain=list(STATUS_LABELS.values()), range=STATUS_COLORS)),
        tooltip=['decision_time:T','status_ru:N','model_score:Q']
    ).properties(height=145), use_container_width=True)
    st.caption('Каждая отметка — отдельное заключение; отсутствующие точки не интерполируются.')

    st.markdown('#### Сравнение диагностических компонентов')
    st.dataframe(pd.DataFrame([
        ['Сформированные оценки / заключения', summary['predictions'], qc['covered']],
        ['Активные предупреждения', summary['alarm_active_decisions'], qc['active_decisions']],
        ['Недоступность ML', summary['abstentions_or_errors'], qc['ml_unavailable']],
        ['Отказы QC', 0, qc['qc_abstentions']],
        ['Начала выходных тревог', summary['new_alarm_starts'], qc['output_starts']],
        ['Возобновления после отказа / разрыва', '—', qc['resumptions']],
    ], columns=['Показатель','ML','ML + QC']).astype(str), hide_index=True, use_container_width=True)
    st.caption(f"Сохранённых исходных начал ML: {qc['retained_ml_starts']}; возобновления не считаются новыми независимыми предупреждениями.")
    with st.expander('Сигналы датчиков', expanded=True):
        st.caption('Поминутные медианы только для визуализации. Агенты используют исходную телеметрию.')
        for sensor in SENSORS:
            name, unit = SENSOR_LABELS[sensor]
            st.markdown(f'**{sensor} — {name}, {unit}**')
            s = sensor_view_data(frame, sensor)
            if not s['value'].notna().any():
                st.caption('Нет доступных показаний.')
                continue
            st.altair_chart(alt.Chart(s).mark_line(color='#438bcf').encode(
                x=alt.X('time:T',title='Время измерения',axis=alt.Axis(format='%H:%M',tickCount=8)),
                y=alt.Y('value:Q',title=unit,scale=alt.Scale(zero=False)),detail='segment:N',tooltip=['time:T','value:Q']
            ).properties(height=130), use_container_width=True)
    with st.expander('Заключение базового конвейера и техническая история'):
        st.caption('Отдельное заключение Coordinator: DHSV-30 и QC не передаются в управляющий контур.')
        st.markdown(base[i]['explanation'])
        st.write(f"Распределение решений Coordinator: {summary['decision_levels']}")
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption(f'Локальная история (без PostgreSQL): {dest}')
    st.download_button('Скачать полную историю CSV', table.to_csv(index=False).encode('utf-8-sig'),
                       file_name=f'{selected.parent.name}_{selected.stem}_d26.csv', mime='text/csv')

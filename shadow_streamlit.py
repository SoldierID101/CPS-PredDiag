"""D23 Streamlit view; imported only when the new research mode is selected."""
from __future__ import annotations

import pandas as pd

from shadow_research_pipeline import list_files, run_file, chart_data, SENSORS


def render(st):
    import altair as alt

    st.subheader('DHSV-30 · Logistic Regression + Quality Agent · Shadow mode')
    st.warning('Некалиброванная оценка класса 2, не вероятность отказа. '
               'Известны ложные DHSV-тревоги при других нарушениях, в частности классе 9. '
               'ML не изменяет решения Coordinator. Только историческое воспроизведение.')
    with st.sidebar:
        event_class = st.selectbox('Каталог сценария (ретроспектива)', [2, 0, 9], key='d23_class')
        files = list_files(event_class)
        if not files:
            st.error('В выбранном каталоге нет WELL-*.parquet')
            return
        selected = st.selectbox('Файл телеметрии', files, format_func=lambda p: p.name, key='d23_file')
        st.caption('900 с истории, 300 с признаков, шаг 300 с. Порог 0,8; 1 подтверждение.')
        clicked = st.button('Запустить DHSV-30', type='primary', key='d23_run')
    if clicked:
        st.session_state.pop('d25_replay', None)
        try:
            with st.spinner('Историческое воспроизведение...'):
                result = run_file(selected)
        except Exception as exc:
            st.error(f'Не удалось выполнить D25: {exc}')
            return
        st.session_state['d25_replay'] = (str(selected), result)
    saved = st.session_state.get('d25_replay')
    if not saved or saved[0] != str(selected):
        st.info('Выбери файл и запусти воспроизведение.')
        return
    frame, table, base, summary, dest = saved[1]
    st.caption(f"{selected.name} · {summary['model_version']} · скважина в обучении: {'да' if summary['training_well'] else 'нет'}")
    a,b,c,d = st.columns(4)
    a.metric('Оценки / точки', f"{summary['predictions']} / {summary['scheduled_decisions']}")
    b.metric('Отказы / ошибки', summary['abstentions_or_errors'])
    c.metric('Новые тревоги', summary['new_alarm_starts'])
    lead = summary['first_new_alarm_lead_minutes']
    d.metric('Первое новое предупреждение', f'{lead:.2f} мин' if lead is not None else '—')
    st.write(f"Активные предупреждения: {summary['alarm_active_decisions']}; решения Coordinator: {summary['decision_levels']}")
    st.caption('Заблаговременность отсчитывается до первого размеченного класса 2; не до физического начала отказа.')
    onset = summary['file_onset_class2']
    st.write(f"Первый класс 2 по разметке: {onset or 'не наблюдался в файле'}")
    if table.empty:
        st.info('Нет 900-секундного непрерывного участка. Прогноз не сформирован.')
        return
    data = chart_data(table)
    x = alt.X('decision_time:T', title='Время измерения')
    y = alt.Y('model_score:Q', title='Некалиброванная оценка', scale=alt.Scale(domain=[0,1]))
    score = alt.Chart(data).mark_line(point=True).encode(x=x, y=y, detail='segment:N', tooltip=['decision_time:T','model_score:Q'])
    threshold = alt.Chart(pd.DataFrame({'threshold':[summary['threshold']]})).mark_rule(color='#d97706', strokeDash=[5,4]).encode(y='threshold:Q')
    starts = alt.Chart(data.loc[data['alarm_new_start'].eq(True)]).mark_point(color='#e11d48', filled=True, size=90).encode(x=x,y=y,tooltip=['decision_time:T','model_score:Q'])
    chart = score + threshold + starts
    if onset:
        marker = alt.Chart(pd.DataFrame({'decision_time':[pd.Timestamp(onset)]})).mark_rule(color='#64748b', strokeWidth=2).encode(x=x)
        chart = chart + marker
    st.altair_chart(chart.properties(height=320), use_container_width=True)
    st.caption('Линия — оценка; оранжевый пунктир — порог; красная точка — новая тревога; серая вертикаль — наблюдаемый класс 2.')
    st.subheader('Сравнение ML и ML + QC')
    qc = summary['advisory']
    a,b,c,d = st.columns(4)
    a.metric('Активные ML / ML + QC', f"{summary['alarm_active_decisions']} / {qc['active_decisions']}")
    b.metric('Отказы QC', qc['qc_abstentions'])
    c.metric('Покрытие ML + QC', f"{100*qc['coverage']:.2f}%" if qc['coverage'] is not None else '—')
    d.metric('Сохранённые начала ML', qc['retained_ml_starts'])
    st.caption('Отказ QC — неизвестное состояние, а не исправность. Постоянный сигнал не доказывает поломку датчика. '
               'QC не изменяет Coordinator. Возобновления после отказа учитываются отдельно.')
    st.write(f"Начала выходных тревог: {qc['output_starts']}; возобновления: {qc['resumptions']}; ML недоступен: {qc['ml_unavailable']}")
    qc_data = table[['decision_time','advisory_status','model_score']].copy()
    qc_data['decision_time'] = pd.to_datetime(qc_data['decision_time'])
    qc_data['status_ru'] = qc_data.advisory_status.map({'warning':'Предупреждение DHSV','below_threshold':'Ниже порога DHSV',
                                                      'qc_abstention':'Отказ QC','ml_unavailable':'ML недоступен'})
    st.altair_chart(alt.Chart(qc_data).mark_tick(thickness=3, size=20).encode(
        x=alt.X('decision_time:T', title='Время измерения'), y=alt.Y('status_ru:N', title='Заключение ML + QC'),
        color=alt.Color('status_ru:N', legend=None), tooltip=['decision_time:T','status_ru:N','model_score:Q']
    ).properties(height=140), use_container_width=True)
    st.subheader('Сигналы датчиков')
    for sensor in SENSORS:
        s = pd.to_numeric(frame[sensor], errors='coerce').resample('60s').median()
        if s.notna().any():
            st.line_chart(s.rename(sensor), height=140)
    st.subheader('Совместная история агентов')
    st.dataframe(table, hide_index=True, use_container_width=True)
    i = st.selectbox('Момент диагностического решения', range(len(table)), index=len(table)-1,
                     format_func=lambda i: str(table.iloc[i]['decision_time']), key='d23_decision')
    row = table.iloc[i]
    st.write(f"ML: {row['status']}; оценка: {row['model_score']:.4f}" if pd.notna(row['model_score']) else f"ML: {row['status']}; оценка отсутствует")
    st.write(f"Тревога ML: {'активна' if bool(row['alarm_active']) else 'не активна'}" if pd.notna(row['alarm_active']) else 'Состояние тревоги неизвестно')
    st.write(f"ML + QC: {row['advisory_status']}; непостоянных доступных датчиков: {row['qc_usable_nonfrozen_sensors']} / 3")
    st.caption('Ниже — отдельное заключение базового конвейера без передачи DHSV-30 в Coordinator.')
    st.markdown(base[i]['explanation'])
    st.caption(f'Локальная история (без PostgreSQL): {dest}')
    st.download_button('Скачать историю CSV', table.to_csv(index=False).encode('utf-8-sig'),
                       file_name=f'{selected.parent.name}_{selected.stem}_d25.csv', mime='text/csv')

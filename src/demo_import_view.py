"""Local demo upload and persistent import progress for the Streamlit app."""

from pathlib import Path

import streamlit as st

from demo_import import cancel_import, list_jobs, read_job, start_import


def _open_match(job):
    st.session_state['open_imported_match'] = job['output_dir']
    st.session_state['navigate_to'] = 'Повтор матча'
    st.rerun(scope='app')


@st.fragment(run_every=2)
def _job_progress(root, job_id):
    job = read_job(root, job_id)
    if not job:
        st.warning('Обработка не найдена. Выберите файл ещё раз.')
        return
    state = job['state']
    st.progress(min(1.0, max(0.0, float(job.get('progress', 0)))),
                text=job.get('message', 'Подготовка записи'))
    if state == 'complete':
        st.success(f"Матч готов: {job.get('rounds', 0)} раундов. Можно смотреть прогнозы и сохранять разбор.")
        if job.get('excluded_rounds'):
            st.caption('Неполные или неподдерживаемые раунды перечислены в сведениях об обработке.')
        if st.button('Открыть готовый матч', type='primary', key='open_completed_import'):
            _open_match(job)
    elif state in {'failed', 'cancelled'}:
        (st.error if state == 'failed' else st.info)(job.get('message', 'Обработка остановлена'))
        st.caption('Исходная запись и прежние результаты сохранены. Можно повторить обработку тем же файлом.')
    else:
        st.caption('Обработка идёт на этом компьютере. Можно перейти в другой раздел и вернуться позже.')
        if st.button('Остановить обработку', key='cancel_demo_import'):
            cancel_import(root, job_id)
            st.info('Запрос остановки принят. Текущий этап обработки должен завершиться.')


def render_demo_import(root):
    root = Path(root)
    st.subheader('Разберите свой матч')
    st.write('Выберите запись CS2 на Mirage. Приложение подготовит позиции, события и снаряжение '
             'для прогнозов всех трёх моделей и разбора раундов.')
    st.caption('Нужен файл .dem, не видео и не архив. Файл обрабатывается локально и не отправляется на внешний сервис. '
               'Для большой записи удобнее указать путь к файлу ниже.')
    uploaded = st.file_uploader('Запись матча', type=['dem'], max_upload_size=1536,
                                key='demo_upload', help='Полная запись CS2 на Mirage, до 1,5 ГБ.')
    if st.button('Обработать выбранную демку', type='primary', disabled=uploaded is None, key='start_uploaded_demo'):
        try:
            with st.spinner('Проверяем запись и запускаем обработку…'):
                job = start_import(root, upload=uploaded, filename=uploaded.name)
            st.session_state['active_import_job'] = job['job_id']
        except (OSError, ValueError, RuntimeError) as error:
            st.error(str(error))
    with st.expander('Файл уже на этом компьютере', expanded=False):
        local_path = st.text_input('Полный путь к .dem', key='demo_local_path',
                                  placeholder=r'C:\Demos\match.dem')
        st.caption('Так не нужно загружать большой файл через браузер. Исходная запись остаётся на своём месте.')
        if st.button('Обработать файл по пути', disabled=not local_path.strip(), key='start_local_demo'):
            try:
                with st.spinner('Проверяем запись и запускаем обработку…'):
                    job = start_import(root, source_path=local_path.strip().strip('"'))
                st.session_state['active_import_job'] = job['job_id']
            except (OSError, ValueError, RuntimeError) as error:
                st.error(str(error))
    active = st.session_state.get('active_import_job')
    if active:
        st.divider()
        _job_progress(root, active)
    previous = list_jobs(root)
    if previous:
        with st.expander('Мои записи', expanded=not active):
            state_names = {'complete': 'Готово', 'running': 'Обрабатывается', 'queued': 'В очереди',
                           'failed': 'Нужна повторная обработка', 'cancelled': 'Остановлено',
                           'cancel_requested': 'Останавливается'}
            for job in previous[:20]:
                col, action = st.columns([4, 1])
                col.write(job.get('source_name', 'Запись матча'))
                col.caption(state_names.get(job['state'], job['state']))
                if job['state'] == 'complete':
                    if action.button('Открыть', key='open_import_' + job['job_id']):
                        _open_match(job)
                elif action.button('Статус', key='show_import_' + job['job_id']):
                    st.session_state['active_import_job'] = job['job_id']
                    st.rerun()
